"""Wave I engine audit regression suite (pure CPU + NumPy, zero torch/diffusers/network)."""

from __future__ import annotations

import ast
import json
import math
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

from koma_h3.critic.critic_gates import audit_step_cache_lipsync_drift
from koma_h3.critic.eval_flywheel import (
    cohens_kappa_with_ci95,
    gate_judge_by_defect_type,
    select_disagreement_audit_slice,
)
from koma_h3.harness import conformal_calibrator
from koma_h3.runtime.backend_registry import DEFAULT_BACKEND_REGISTRY, select_backend
from koma_h3.runtime.native_av_diffusion import (
    NativeDiffusersAVExecutor,
    _write_video_frames_png_strip,
)
from koma_h3.runtime.native_av_ops import MultiShotNarrativeRoPE
from koma_h3.runtime.native_executors import resolve_ffmpeg_executable
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy, VRAMStageGuard
from koma_h3.runtime.pi_h3_graph import (
    PI_H3_DWD_DECODE_NODE,
    build_pi_h3_workflow,
    pi_h3_runtime_metadata,
)
from koma_h3.runtime.step_cache import LowRankModulationCache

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

_WAVE_I_FILES: tuple[str, ...] = (
    "koma_h3/runtime/native_vram_stage.py",
    "koma_h3/runtime/step_cache.py",
    "koma_h3/runtime/native_av_diffusion.py",
    "koma_h3/runtime/native_executors.py",
    "koma_h3/runtime/backend_registry.py",
    "koma_h3/runtime/native_av_ops.py",
    "koma_h3/runtime/pi_h3_graph.py",
    "koma_h3/critic/critic_gates.py",
    "koma_h3/critic/eval_flywheel.py",
    "koma_h3/harness/conformal_calibrator.py",
    "tests/test_wave_i_engine_audit.py",
)


def _stub_manifest() -> dict[str, object]:
    return {
        "dit": {"filename": "minimax_h3_test.safetensors", "weight_dtype": "fp8_e4m3fn"},
        "text_encoder": {"filename": "umt5_test.safetensors", "clip_type": "minimax_h3", "device": "cpu"},
        "video_vae": {"filename": "video_vae_test.safetensors"},
        "audio_vae": {"filename": "audio_vae_test.safetensors"},
    }


def _stub_ir(steps: int = 4) -> types.SimpleNamespace:
    blk = types.SimpleNamespace(
        block_id="blk_01",
        index=0,
        role="hook",
        duration_s=1.0,
        frame_count=17,
        fps=24,
        camera_framing="MS",
        focal_length_mm=35,
        speaker_id="s1",
        emotion="calm",
        dialogue_zh="",
        ref_audio="",
        acting_route={},
        negative_prompt_safe="blur",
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
        physical_concept="clockwork bird takes off",
        blocks=(blk,),
        color_script=({"color_script": {"palette_name": "brass"}},),
        story_script={"setting": "workshop"},
    )


class TestVRAMGuardDriverDefault(unittest.TestCase):
    def test_defaults_to_driver_device_used_and_logs_counter_source(self) -> None:
        mib = 1024.0 * 1024.0
        state = {"used": 2000}

        def _mem_info() -> tuple[int, int]:
            return (int((8192 - state["used"]) * mib), int(8192 * mib))

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            memory_allocated=lambda: int(500 * mib),
            max_memory_allocated=lambda: int(900 * mib),
            max_memory_reserved=lambda: int(1100 * mib),
            mem_get_info=_mem_info,
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: None,
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda)

        # Residual grows only in driver counter (allocator stays flat at 500 MiB!).
        guard = VRAMStageGuard(
            policy=NativeExecutionPolicy(verify_zero_residual_after_unload=True),
            residual_tolerance_mib=64.0,
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with guard.stage("dit_stage", "wan22_dit"):
                state["used"] = 6800
                guard.note_op("forward")
                state["used"] = 2400  # 400 MiB leak > 64 MiB tolerance
        rec = guard.records[0]
        self.assertEqual(rec.guard_counter_source, "driver_device_used")
        self.assertEqual(rec.vram_peak_mib, 6800.0)
        self.assertEqual(rec.device_used_peak_mib, 6800.0)
        self.assertEqual(rec.torch_allocated_peak_mib, 900.0)
        self.assertFalse(rec.unloaded_cleanly)
        self.assertEqual(rec.to_dict()["guard_counter_source"], "driver_device_used")

        # Fallback to torch_allocated when mem_get_info unavailable.
        fake_cuda_no_info = types.SimpleNamespace(
            is_available=lambda: True,
            memory_allocated=lambda: int(777 * mib),
            max_memory_allocated=lambda: int(888 * mib),
            max_memory_reserved=lambda: int(999 * mib),
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: None,
        )
        g_alloc = VRAMStageGuard()
        with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=fake_cuda_no_info)}):
            with g_alloc.stage("alloc_only", "wan22_dit"):
                pass
        self.assertEqual(g_alloc.records[0].guard_counter_source, "torch_allocated")
        self.assertEqual(g_alloc.records[0].vram_peak_mib, 777.0)

        # Custom probe overrides driver default.
        g_custom = VRAMStageGuard(vram_probe_fn=lambda: 123.5)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with g_custom.stage("custom_stage", "wan22_dit"):
                pass
        self.assertEqual(g_custom.records[0].guard_counter_source, "custom_probe")
        self.assertEqual(g_custom.records[0].vram_peak_mib, 123.5)

        # Pure CPU fallback when torch is absent.
        g_cpu = VRAMStageGuard()
        with mock.patch.dict(sys.modules, {"torch": None}):
            with g_cpu.stage("cpu_stage", "cpu"):
                pass
        self.assertEqual(g_cpu.records[0].guard_counter_source, "cpu_fallback")
        self.assertIsNone(g_cpu.records[0].vram_peak_mib)
        json.dumps(g_cpu.records[0].to_dict(), allow_nan=False)


class TestLowRankModulationCache(unittest.TestCase):
    def test_exact_low_rank_recovery_and_compression_telemetry(self) -> None:
        rng = np.random.default_rng(7)
        t_len, d_dim, true_rank = 30, 128, 2
        u = rng.standard_normal((t_len, true_rank))
        v = rng.standard_normal((true_rank, d_dim))
        traj = (u @ v).astype(np.float32)

        cache = LowRankModulationCache(rank=2, power_iters=6, seed=42)
        meta = cache.fit_and_compress("blk_0.adaln", traj)
        recon = cache.reconstruct("blk_0.adaln")
        step_5 = cache.reconstruct("blk_0.adaln", step_idx=5)

        self.assertEqual(recon.shape, traj.shape)
        self.assertEqual(recon.dtype, np.float32)
        np.testing.assert_allclose(recon, traj, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(step_5, traj[5], atol=1e-4, rtol=1e-4)
        self.assertGreater(meta["compression_ratio"], 5.0)
        self.assertGreater(meta["cache_memory_reduction_pct"], 80.0)
        self.assertLess(meta["relative_frobenius_error"], 1e-4)

        tel = cache.telemetry()
        self.assertEqual(tel["cached_keys"], ["blk_0.adaln"])
        self.assertEqual(tel["compression_ratio"], meta["compression_ratio"])
        self.assertEqual(tel["cache_memory_reduction_pct"], meta["cache_memory_reduction_pct"])
        json.dumps(tel, allow_nan=False)

        cache.reset()
        self.assertEqual(cache.telemetry()["cached_keys"], [])
        with self.assertRaises(KeyError):
            cache.reconstruct("blk_0.adaln")
        with self.assertRaises(ValueError):
            LowRankModulationCache(rank=0)


class TestNativeDiffusersWan22Recipe(unittest.TestCase):
    def test_offline_hf_cache_discovery_skips_incomplete_and_finds_complete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td) / "hub"
            gguf_snap = hub / "models--QuantStack--Wan2.2-TI2V-5B-GGUF" / "snapshots" / "rev1"
            diff_snap = hub / "models--Wan-AI--Wan2.2-TI2V-5B-Diffusers" / "snapshots" / "rev2"
            gguf_snap.mkdir(parents=True)
            diff_snap.mkdir(parents=True)
            (gguf_snap / "Wan2.2-TI2V-5B-Q4_K_M.gguf").write_bytes(b"GGUF_OK")
            (gguf_snap / "partial.gguf.incomplete").write_bytes(b"PARTIAL")
            (diff_snap / "model_index.json").write_text("{}", encoding="utf-8")

            with mock.patch.dict(os.environ, {"HF_HOME": td, "HF_HUB_CACHE": str(hub)}):
                with mock.patch("koma_h3.runtime.native_av_diffusion._module_available", return_value=False):
                    found = NativeDiffusersAVExecutor().discover_local_video_models()

            paths = {Path(item["path"]).name for item in found}
            self.assertIn("Wan2.2-TI2V-5B-Q4_K_M.gguf", paths)
            self.assertIn("rev2", paths)
            self.assertNotIn("partial.gguf.incomplete", paths)
            self.assertTrue(all(item["local_files_only"] is True for item in found))

    def test_wan22_gguf_recipe_loader_and_png_strip_fallback(self) -> None:
        calls: list[tuple[str, dict[str, object]]] = []

        class _FakeGGUF:
            def __init__(self, *, compute_dtype: object) -> None:
                self.compute_dtype = compute_dtype

        class _FakeTransformer:
            @classmethod
            def from_single_file(cls, path: str, **kwargs: object) -> object:
                calls.append(("transformer", {"path": path, **kwargs}))
                return types.SimpleNamespace(config=types.SimpleNamespace(in_channels=48, out_channels=48))

        class _FakeVAE:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                calls.append(("vae", {"path": path, **kwargs}))
                return types.SimpleNamespace(config=types.SimpleNamespace(z_dim=48, in_channels=12))

        class _FakeSched:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                calls.append(("scheduler", {"path": path, **kwargs}))
                return "UNIPC_SCHED"

        class _FakeWanPipeline:
            def __init__(self, **kwargs: object) -> None:
                calls.append(("wan_pipeline", dict(kwargs)))
                self.kwargs = kwargs

        class _FakeTok:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                calls.append(("tokenizer", {"path": path, **kwargs}))
                return "TOKENIZER"

        class _FakeUMT5:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                calls.append(("umt5", {"path": path, **kwargs}))
                return "UMT5"

        fake_diff = types.SimpleNamespace(
            GGUFQuantizationConfig=_FakeGGUF,
            WanTransformer3DModel=_FakeTransformer,
            AutoencoderKLWan=_FakeVAE,
            UniPCMultistepScheduler=_FakeSched,
            WanPipeline=_FakeWanPipeline,
        )
        fake_tf = types.SimpleNamespace(AutoTokenizer=_FakeTok, UMT5EncoderModel=_FakeUMT5)
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            bfloat16="bf16",
            float32="fp32",
        )
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "wan_diffusers"
            base.mkdir()
            (base / "model_index.json").write_text("{}", encoding="utf-8")
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            ex = NativeDiffusersAVExecutor(diffusers_base_path=base)
            with mock.patch.dict(sys.modules, {"diffusers": fake_diff, "transformers": fake_tf}):
                pipe, err = ex._load_diffusers_pipeline(gguf, "wan22_ti2v_5b", fake_torch)
            self.assertEqual(err, "")
            self.assertIsInstance(pipe, _FakeWanPipeline)
            pipe_call = dict(calls)["wan_pipeline"]
            self.assertTrue(pipe_call["expand_timesteps"])
            tr_call = dict(calls)["transformer"]
            self.assertEqual(tr_call["config"], str(base))
            self.assertEqual(tr_call["subfolder"], "transformer")
            self.assertTrue(tr_call["local_files_only"])
            self.assertEqual(tr_call["device"], "cpu")
            self.assertIsInstance(tr_call["quantization_config"], _FakeGGUF)

            # PNG strip fallback when ffmpeg is absent.
            strip_path = Path(td) / "strip.png"
            frames = [np.zeros((8, 12, 3), dtype=np.uint8), np.full((8, 12, 3), 200, dtype=np.uint8)]
            n_out = _write_video_frames_png_strip(frames, strip_path)
            self.assertEqual(n_out, 2)
            self.assertTrue(strip_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            class _SimplePipe:
                def __init__(self) -> None:
                    self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(in_channels=48, out_channels=48))
                    self.vae = types.SimpleNamespace(
                        config=types.SimpleNamespace(z_dim=48, in_channels=12),
                        enable_tiling=lambda **kw: None,
                        to=lambda dev: self.vae,
                        decode=lambda lat: types.SimpleNamespace(sample=frames),
                    )
                    self.text_encoder = types.SimpleNamespace(to=lambda dev: None)

                def __call__(self, **kw: object) -> object:
                    self.last_output_type = kw.get("output_type")
                    return types.SimpleNamespace(frames="LATENT_SENTINEL")

            ex_png = NativeDiffusersAVExecutor(_pipeline_factory=lambda **kw: _SimplePipe())
            with mock.patch("koma_h3.runtime.native_executors.resolve_ffmpeg_executable", return_value=None):
                rep = ex_png.execute_diffusion(_stub_ir(), out_dir=Path(td) / "out", dry_run=False, model_path=gguf)
            self.assertEqual(rep.status, "executed_in_process")
            self.assertEqual(rep.artifacts["export_format"], "png_strip")
            self.assertTrue(Path(rep.artifacts["output_png_strip"]).is_file())
            self.assertIn("device_used_peak_mib", rep.metrics)
            self.assertIn("torch_allocated_peak_mib", rep.metrics)
            self.assertIn("host_rss_peak_mib", rep.metrics)
            self.assertIn("host_private_bytes_mib", rep.metrics)
            self.assertIn("guard_counter_sources", rep.metrics)
            json.dumps(rep.to_dict(), allow_nan=False)

    def test_cached_forward_unwraps_and_rewraps_tuple_and_sample_outputs(self) -> None:
        from koma_h3.runtime.step_cache import StepCacheConfig

        class _SampleOut:
            def __init__(self, *, sample: object) -> None:
                self.sample = sample

        frames = [np.zeros((8, 12, 3), dtype=np.uint8)]
        tuple_calls: list[int] = []
        sample_calls: list[int] = []

        class _TupleTransformer:
            config = types.SimpleNamespace(in_channels=48, out_channels=48)

            def forward(self, hidden_states: np.ndarray, *, return_dict: bool = True) -> object:
                tuple_calls.append(1)
                pred = hidden_states + 2.0
                return (pred,) if return_dict is False else _SampleOut(sample=pred)

        class _TuplePipe:
            def __init__(self) -> None:
                self.transformer = _TupleTransformer()
                self.vae = types.SimpleNamespace(
                    config=types.SimpleNamespace(z_dim=48, in_channels=12),
                    enable_tiling=lambda **kw: None,
                    to=lambda dev: self.vae,
                    decode=lambda lat: types.SimpleNamespace(sample=frames),
                )
                self.text_encoder = types.SimpleNamespace(to=lambda dev: None)
                self.observed: list[object] = []

            def __call__(self, **kw: object) -> object:
                h = np.ones((1, 4), dtype=np.float32)
                for step_idx in range(6):
                    ret_dict = step_idx < 4
                    out = self.transformer.forward(h, return_dict=ret_dict)
                    if ret_dict is False:
                        assert isinstance(out, tuple) and len(out) == 1
                        sample_calls.append(step_idx)
                        h = out[0]
                    else:
                        assert isinstance(out, _SampleOut)
                        h = out.sample
                    self.observed.append(out)
                return types.SimpleNamespace(frames=h)

        pipe_obj = _TuplePipe()
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            ex = NativeDiffusersAVExecutor(
                step_cache_config=StepCacheConfig(every=2, keep_first_steps=1, keep_last_steps=1, total_steps=6),
                _pipeline_factory=lambda **kw: pipe_obj,
                _video_writer_fn=lambda f, out_p, fps=24.0: (out_p.write_bytes(b"MP4"), len(f))[1],
            )
            rep = ex.execute_diffusion(_stub_ir(steps=6), out_dir=Path(td) / "out", dry_run=False, model_path=gguf)

        self.assertEqual(rep.status, "executed_in_process")
        self.assertEqual(sample_calls, [4, 5])
        # Steps 0,1,3,5 computed; steps 2,4 reused!
        self.assertEqual(len(tuple_calls), 4)
        self.assertEqual(rep.metrics["step_cache_events"]["reused_steps"], 2)
        self.assertEqual(rep.metrics["step_cache_events"]["resets"], 0)
        self.assertFalse(rep.artifacts["step_cache_telemetry"]["has_cached_residual"])
        self.assertIsNone(pipe_obj.transformer)
        np.testing.assert_allclose(pipe_obj.observed[-1][0], np.full((1, 4), 13.0, dtype=np.float32))
        json.dumps(rep.to_dict(), allow_nan=False)

    def test_group_offloaded_dit_unload_and_vae_inference_mode(self) -> None:
        from contextlib import contextmanager

        events: list[str] = []
        frames = [np.zeros((8, 12, 3), dtype=np.uint8)]

        class _HookedTransformer:
            config = types.SimpleNamespace(in_channels=48, out_channels=48)

            def enable_group_offload(self, **kw: object) -> None:
                events.append("group_offload")

            def to(self, dev: str) -> None:
                raise AssertionError(f"group-offloaded model must not call .to({dev!r}) before hook removal")

            def forward(self, h: np.ndarray, *, return_dict: bool = False) -> tuple[np.ndarray]:
                return (h + 1.0,)

        class _FakeVAE:
            config = types.SimpleNamespace(z_dim=48, in_channels=12)

            def enable_tiling(self, **kw: object) -> None:
                events.append("vae_tiling")

            def to(self, dev: str) -> "_FakeVAE":
                events.append(f"vae_to:{dev}")
                return self

            def decode(self, lat: object, *, return_dict: bool = False) -> tuple[object]:
                events.append("vae_decode")
                return (frames,)

        class _HookedPipe:
            def __init__(self) -> None:
                self.transformer = _HookedTransformer()
                self.vae = _FakeVAE()
                self.text_encoder = types.SimpleNamespace(to=lambda dev: None)

            def __call__(self, **kw: object) -> object:
                out = self.transformer.forward(np.zeros((1, 2), dtype=np.float32), return_dict=False)
                return types.SimpleNamespace(frames=out[0])

        @contextmanager
        def _fake_infer_mode():
            events.append("infer_enter")
            try:
                yield
            finally:
                events.append("infer_exit")

        pipe_obj = _HookedPipe()
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            inference_mode=_fake_infer_mode,
        )
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            with mock.patch("koma_h3.runtime.native_av_diffusion._module_available", return_value=False):
                ex = NativeDiffusersAVExecutor(
                    _pipeline_factory=lambda **kw: pipe_obj,
                    _video_writer_fn=lambda f, out_p, fps=24.0: (out_p.write_bytes(b"MP4"), len(f))[1],
                )
                with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                    rep = ex.execute_diffusion(_stub_ir(steps=2), out_dir=Path(td) / "out", dry_run=False, model_path=gguf)

        self.assertEqual(rep.status, "executed_in_process")
        self.assertIsNone(pipe_obj.transformer)
        self.assertIn("infer_enter", events)
        self.assertLess(events.index("infer_enter"), events.index("vae_decode"))
        self.assertLess(events.index("vae_decode"), events.index("infer_exit"))
        self.assertEqual(events[-1], "vae_to:cpu")
        json.dumps(rep.to_dict(), allow_nan=False)

    def test_5d_video_frames_unwrap_and_broken_pipe_surfaces_stderr(self) -> None:
        from koma_h3.runtime.native_av_diffusion import _unwrap_video_frames, _write_video_frames_mp4

        batch_5d = np.zeros((1, 5, 16, 24, 3), dtype=np.float32)
        unwrapped = _unwrap_video_frames(batch_5d)
        self.assertEqual(unwrapped.shape, (5, 16, 24, 3))

        with tempfile.TemporaryDirectory() as td:
            strip_path = Path(td) / "strip5d.png"
            self.assertEqual(_write_video_frames_png_strip(batch_5d, strip_path), 5)
            self.assertTrue(strip_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            # BrokenPipeError during write must surface ffmpeg stderr tail instead of masking it.
            class _BrokenStdin:
                def write(self, data: bytes) -> int:
                    raise BrokenPipeError("broken pipe")

                def close(self) -> None:
                    return None

            class _FakeProc:
                def __init__(self, *args: object, stderr: object = None, **kw: object) -> None:
                    self.stdin = _BrokenStdin()
                    self._stderr = stderr

                def wait(self) -> int:
                    if self._stderr is not None:
                        self._stderr.write(b"fake_ffmpeg_codec_error")  # type: ignore[union-attr]
                    return 1

            fake_ffmpeg = Path(td) / "ffmpeg.exe"
            fake_ffmpeg.write_bytes(b"MZ")
            with (
                mock.patch("koma_h3.runtime.native_executors.resolve_ffmpeg_executable", return_value=fake_ffmpeg),
                mock.patch("subprocess.Popen", _FakeProc),
            ):
                with self.assertRaisesRegex(RuntimeError, "fake_ffmpeg_codec_error"):
                    _write_video_frames_mp4(batch_5d, Path(td) / "out.mp4", fps=24.0)

            # Verify postprocess_video returning 5D ndarray unwraps to (T, H, W, 3).
            seen_shapes: list[tuple[int, ...]] = []

            class _Pipe5D:
                def __init__(self) -> None:
                    self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(in_channels=48, out_channels=48))
                    self.vae = types.SimpleNamespace(
                        config=types.SimpleNamespace(z_dim=48, in_channels=12),
                        enable_tiling=lambda **kw: None,
                        to=lambda dev: self.vae,
                        decode=lambda lat: types.SimpleNamespace(sample=batch_5d),
                    )
                    self.video_processor = types.SimpleNamespace(
                        postprocess_video=lambda video, output_type="np": batch_5d
                    )
                    self.text_encoder = types.SimpleNamespace(to=lambda dev: None)

                def __call__(self, **kw: object) -> object:
                    return types.SimpleNamespace(frames="LAT")

            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            ex = NativeDiffusersAVExecutor(
                _pipeline_factory=lambda **kw: _Pipe5D(),
                _video_writer_fn=lambda f, out_p, fps=24.0: (
                    seen_shapes.append(tuple(f.shape)),
                    out_p.write_bytes(b"MP4"),
                    int(f.shape[0]),
                )[2],
            )
            rep = ex.execute_diffusion(_stub_ir(steps=2), out_dir=Path(td) / "out", dry_run=False, model_path=gguf)
            self.assertEqual(rep.status, "executed_in_process")
            self.assertEqual(seen_shapes, [(5, 16, 24, 3)])
            self.assertEqual(rep.metrics["frames_written"], 5)


class TestResolveFfmpegExecutable(unittest.TestCase):
    def test_falls_back_to_imageio_ffmpeg_and_windows_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_exe = Path(td) / "ffmpeg-win64.exe"
            fake_exe.write_bytes(b"MZ")
            fake_mod = types.SimpleNamespace(get_ffmpeg_exe=lambda: str(fake_exe))
            with (
                mock.patch.dict(os.environ, {"OPEN_KOMA_FFMPEG": "", "FFMPEG_BIN": ""}, clear=False),
                mock.patch("koma_h3.core.paths.shutil.which", return_value=None),
                mock.patch("koma_h3.core.paths.importlib.util.find_spec", return_value=object()),
                mock.patch.dict(sys.modules, {"imageio_ffmpeg": fake_mod}),
            ):
                found = resolve_ffmpeg_executable()
            self.assertEqual(found, fake_exe)

        resolved_real = resolve_ffmpeg_executable()
        if resolved_real is not None:
            self.assertTrue(resolved_real.is_file())


class TestBackendRegistryOptInDescriptors(unittest.TestCase):
    def test_new_opt_in_backends_do_not_change_auto_selection(self) -> None:
        for bid, min_vram, native_audio in (
            ("h3_ncnn_vulkan", 6.0, True),
            ("tela_cpp", 4.0, False),
            ("ltx_2_5", 8.0, True),
        ):
            spec = DEFAULT_BACKEND_REGISTRY.get(bid)
            self.assertFalse(spec.auto_eligible, bid)
            self.assertEqual(spec.min_vram_gb, min_vram, bid)
            self.assertEqual(spec.supports_native_audio, native_audio, bid)
            json.dumps(spec.to_dict(), allow_nan=False)

        self.assertEqual(select_backend("auto", vram_gb=8.0, apache_only=False).backend_id, "minimax_h3")
        self.assertEqual(select_backend("auto", vram_gb=8.0, apache_only=True).backend_id, "wan22_apache")
        self.assertEqual(select_backend("h3_ncnn_vulkan", vram_gb=6.0).backend_id, "h3_ncnn_vulkan")
        self.assertEqual(select_backend("tela_cpp", vram_gb=4.0).backend_id, "tela_cpp")
        self.assertEqual(select_backend("ltx_2_5", vram_gb=8.0).backend_id, "ltx_2_5")
        with self.assertRaises(ValueError):
            select_backend("h3_ncnn_vulkan", vram_gb=4.0)


class TestAct2CutCausalMaskAndPiH3Dwd(unittest.TestCase):
    def test_act2cut_shot_causal_mask(self) -> None:
        res = MultiShotNarrativeRoPE.build_act2cut_shot_causal_mask([3, 4, 2], overlap_carry=1)
        self.assertEqual(res["total_frames"], 9)
        mask = res["mask"]
        # Shot 0 [0,3): attends only to 0,1,2.
        self.assertEqual(mask[0], [1, 1, 1, 0, 0, 0, 0, 0, 0])
        # Shot 1 [3,7): attends to trailing frame 2 of shot 0 plus 3,4,5,6 (not 0,1 or 7,8).
        self.assertEqual(mask[3], [0, 0, 1, 1, 1, 1, 1, 0, 0])
        # Shot 2 [7,9): attends to trailing frame 6 of shot 1 plus 7,8 (not shot 0).
        self.assertEqual(mask[8], [0, 0, 0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(res["carry_edges"], [
            {"from_shot": 0, "to_shot": 1, "carried_frames": [2]},
            {"from_shot": 1, "to_shot": 2, "carried_frames": [6]},
        ])
        json.dumps(res, allow_nan=False)

        with self.assertRaises(ValueError):
            MultiShotNarrativeRoPE.build_act2cut_shot_causal_mask([])
        with self.assertRaises(ValueError):
            MultiShotNarrativeRoPE.build_act2cut_shot_causal_mask([2, 0])
        with self.assertRaises(ValueError):
            MultiShotNarrativeRoPE.build_act2cut_shot_causal_mask([2, 2], overlap_carry=-1)

    def test_pi_h3_use_dwd_decode_and_fl2va_compatibility(self) -> None:
        meta = pi_h3_runtime_metadata()
        self.assertFalse(meta["fl2va_dwd_compatible"])
        self.assertIn("FL2VA", meta["fl2va_compatibility_note"])

        manifest = _stub_manifest()
        wf_dwd = build_pi_h3_workflow(manifest, "hero shot", use_dwd_head=False, use_dwd_decode=True)
        self.assertIn(PI_H3_DWD_DECODE_NODE, {n["class_type"] for n in wf_dwd.values()})

        wf_vae = build_pi_h3_workflow(manifest, "hero shot", use_dwd_head=False, use_dwd_decode=False)
        self.assertIn("VAEDecode", {n["class_type"] for n in wf_vae.values()})

        wf_fl2va_fallback = build_pi_h3_workflow(manifest, "fl2va shot", mode="fl2va")
        self.assertIn("VAEDecode", {n["class_type"] for n in wf_fl2va_fallback.values()})
        self.assertNotIn(PI_H3_DWD_DECODE_NODE, {n["class_type"] for n in wf_fl2va_fallback.values()})

        with self.assertRaisesRegex(ValueError, "FL2VA"):
            build_pi_h3_workflow(manifest, "fl2va bad", mode="fl2va", use_dwd_decode=True)


class TestLipsyncLagOffsetAndEvalFlywheelCI(unittest.TestCase):
    def test_lipsync_drift_catches_equal_energy_timing_slip(self) -> None:
        t = np.arange(60, dtype=np.float64)
        audio = 0.5 + 0.4 * np.sin(2.0 * math.pi * t / 15.0) * np.exp(-((t - 30.0) ** 2) / 180.0)
        ref = audio.copy()
        # Pure circular shift by 3 frames: identical mean/std/energy amplitude!
        shifted = np.roll(ref, 3)
        np.testing.assert_allclose(np.mean(shifted), np.mean(ref), atol=1e-9)
        np.testing.assert_allclose(np.std(shifted), np.std(ref), atol=1e-9)

        # Even with generous max_lag_ms, max_allowed_lag_frames=2 catches the 3-frame shift.
        res = audit_step_cache_lipsync_drift(
            ref,
            shifted,
            audio,
            fps=24.0,
            max_lag_ms=200.0,
            max_allowed_lag_frames=2,
            min_ref_corr=-1.0,
            max_audio_corr_drop=2.0,
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["ref_lag_frames"], 0)
        self.assertEqual(res["cached_lag_frames"], 3)
        self.assertEqual(res["lag_shift_frames"], 3)
        self.assertEqual(res["max_allowed_lag_frames"], 2)
        self.assertIn("lag_shift_frames:3", res["reason"])
        json.dumps(res, allow_nan=False)

    def test_select_disagreement_audit_slice_orders_pass_fail_first(self) -> None:
        self.assertIs(conformal_calibrator.select_disagreement_audit_slice, select_disagreement_audit_slice)
        records = [
            {"clip_id": "c_agree_ok", "rule_pass": True, "judge_pass": True},
            {"clip_id": "c_fp_b", "rule_pass": False, "judge_pass": True},
            {"clip_id": "c_pf_b", "rule_pass": True, "judge_pass": False},
            {"clip_id": "c_agree_bad", "rule_pass": False, "judge_pass": False},
            {"clip_id": "c_fp_a", "rule_pass": False, "judge_pass": True},
            {"clip_id": "c_pf_a", "rule_pass": True, "judge_pass": False},
        ]
        ordered = select_disagreement_audit_slice(records)
        self.assertEqual([r["clip_id"] for r in ordered], ["c_pf_a", "c_pf_b", "c_fp_a", "c_fp_b"])
        self.assertEqual(ordered[0]["disagreement_kind"], "rule_pass_judge_fail")
        self.assertEqual(ordered[2]["disagreement_kind"], "rule_fail_judge_pass")
        self.assertEqual(len(select_disagreement_audit_slice(records, max_items=2)), 2)
        json.dumps(ordered, allow_nan=False)

    def test_gate_judge_ci_lower_bound_blocks_n100_kappa070(self) -> None:
        # Balanced n=100: TP=43, TN=42, FP=8, FN=7 -> kappa=0.70, ci95_low~0.56 -> BLOCKED!
        records = (
            [{"defect_type": "timing", "human_pass": True, "judge_pass": True}] * 43
            + [{"defect_type": "timing", "human_pass": True, "judge_pass": False}] * 7
            + [{"defect_type": "timing", "human_pass": False, "judge_pass": False}] * 42
            + [{"defect_type": "timing", "human_pass": False, "judge_pass": True}] * 8
        )
        kinfo = cohens_kappa_with_ci95(
            [r["human_pass"] for r in records],
            [r["judge_pass"] for r in records],
        )
        self.assertAlmostEqual(kinfo["kappa"], 0.70, delta=0.01)
        self.assertAlmostEqual(kinfo["ci95_low"], 0.56, delta=0.02)

        gated = gate_judge_by_defect_type(records, min_kappa=0.70, min_labeled_failures=15, max_frr=0.15)
        self.assertEqual(gated["enforcing_types"], [])
        self.assertEqual(gated["blocked_types"], ["timing"])
        self.assertTrue(any("kappa_ci95_low_below_min" in r for r in gated["defect_types"]["timing"]["block_reasons"]))

        # Point-estimate mode can still be requested explicitly.
        legacy = gate_judge_by_defect_type(
            records,
            min_kappa=0.70,
            min_labeled_failures=15,
            max_frr=0.15,
            use_ci_lower_bound=False,
        )
        self.assertEqual(legacy["enforcing_types"], ["timing"])
        json.dumps(gated, allow_nan=False)


class TestWaveIHygiene(unittest.TestCase):
    def test_utf8_lf_no_banned_imports_and_allow_nan_false(self) -> None:
        for rel in _WAVE_I_FILES:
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

    def test_clean_subprocess_import_and_no_http_tokens(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.runtime.native_vram_stage, koma_h3.runtime.step_cache, "
            "koma_h3.runtime.native_av_diffusion, koma_h3.runtime.native_executors, "
            "koma_h3.runtime.backend_registry, koma_h3.runtime.native_av_ops, "
            "koma_h3.runtime.pi_h3_graph, koma_h3.critic.critic_gates, "
            "koma_h3.critic.eval_flywheel, koma_h3.harness.conformal_calibrator; "
            "banned = ('torch', 'diffusers', 'PIL', 'qwen_tts', 'soundfile', 'cv2', 'transformers', 'onnxruntime'); "
            "bad = [m for m in banned if m in sys.modules]; "
            "assert not bad, bad; print('WAVE_I_CLEAN_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("WAVE_I_CLEAN_OK", proc.stdout)

        src = (REPO_ROOT / "koma_h3/runtime/native_av_diffusion.py").read_text(encoding="utf-8")
        for token in ("urllib", "requests", "http.client", "socket", "8188"):
            self.assertNotIn(token, src, token)


if __name__ == "__main__":
    unittest.main()
