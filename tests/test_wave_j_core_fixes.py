"""Wave J (v1.0.0-rc1) core fixes regression suite.

Pure CPU + NumPy, zero network, zero downloads, zero top-level
torch/diffusers/PIL/cv2/voxcpm imports.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import pickle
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

from koma_h3.runtime.av_diffusion import (
    NativeDiffusersAVExecutor,
    _StepCacheTransformerProxy,
    compute_prompt_pair_cache_key,
)
from koma_h3.runtime.native_vram_stage import ExternalServiceForbiddenError
from koma_h3.runtime.step_cache import FixedScheduleStepCache, StepCacheConfig
from koma_h3.satsuei.canonical_upscale import _estimate_max_frame_offset
from koma_h3.wish_brain._story_room_craft import request_live_scene_craft_payload

_BANNED_TOP_LEVEL = frozenset({
    "torch",
    "diffusers",
    "PIL",
    "cv2",
    "voxcpm",
    "qwen_tts",
    "soundfile",
    "transformers",
    "onnxruntime",
})

_WAVE_J_CORE_FILES: tuple[str, ...] = (
    "koma_h3/runtime/av_diffusion/__init__.py",
    "koma_h3/satsuei/canonical_upscale.py",
    "koma_h3/wish_brain/_story_room_runner.py",
    "tests/test_wave_j_core_fixes.py",
)


def _stub_ir(*, steps: int = 20, frames: int = 17, prompt: str = "clockmaker in warm lamp light") -> types.SimpleNamespace:
    blk = types.SimpleNamespace(
        block_id="blk_01",
        index=0,
        role="hook",
        duration_s=1.0,
        frame_count=frames,
        fps=24,
        camera_framing="MS",
        focal_length_mm=35,
        speaker_id="clockmaker",
        emotion="calm",
        dialogue_zh="",
        ref_audio="",
        acting_route={},
        negative_prompt_safe="blur, watermark",
        transition_out="hard_cut",
    )
    return types.SimpleNamespace(
        width=512,
        height=288,
        target_width=512,
        target_height=288,
        steps=steps,
        bpm=None,
        planned_holds=(),
        physical_concept=prompt,
        blocks=(blk,),
        color_script=({"color_script": {"palette_name": "brass"}},),
        story_script={"setting": "watch shop"},
    )


class _MockLiveWriter:
    writer_kind = "native_llama_cpp"

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.response


class _FakeTensorLike:
    """Minimal duck-typed tensor supporting `.detach()`, `.cpu()`, `.reshape()`, `.min()`, `.max()`, `.mean()`."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    def detach(self) -> "_FakeTensorLike":
        return self

    def cpu(self) -> "_FakeTensorLike":
        return self

    def reshape(self, *shape: int) -> np.ndarray:
        return self._arr.reshape(*shape)


class TestStepCacheTransformerProxy(unittest.TestCase):
    def _run_simulated_cfg_pipe(self, *, use_stream: bool, steps: int = 20, expand_ts: bool = False) -> dict[str, object]:
        frames = [np.zeros((8, 12, 3), dtype=np.uint8)]
        hook_events: list[str] = []
        inner_calls: list[tuple[str, float]] = []

        class _SampleOut:
            def __init__(self, *, sample: object) -> None:
                self.sample = sample

        class _HookedTransformer:
            def __init__(self) -> None:
                self.config = types.SimpleNamespace(in_channels=48, out_channels=48)
                self.dtype = "bf16"
                self.stream_hook_installed = False

            def enable_group_offload(self, **kw: object) -> None:
                if kw.get("use_stream"):
                    self.stream_hook_installed = True
                    orig = self.forward

                    def _stream_wrapped_forward(*args: object, **kwargs: object) -> object:
                        hook_events.append("stream_hook_pre")
                        out = orig(*args, **kwargs)
                        hook_events.append("stream_hook_post")
                        return out

                    # Simulate accelerate mutating forward on the real inner transformer.
                    self.forward = _stream_wrapped_forward  # type: ignore[method-assign]

            def __call__(self, *args: object, **kwargs: object) -> object:
                return self.forward(*args, **kwargs)

            def forward(
                self,
                hidden_states: np.ndarray,
                *,
                timestep: object = None,
                encoder_hidden_states: str = "cond",
                return_dict: bool = True,
            ) -> object:
                ts_val = (
                    float(timestep.reshape(-1).max())
                    if hasattr(timestep, "reshape")
                    else float(timestep)  # type: ignore[arg-type]
                )
                inner_calls.append((encoder_hidden_states, ts_val))
                offset = 10.0 if encoder_hidden_states == "cond" else -3.0
                out = hidden_states + offset
                return (out,) if return_dict is False else _SampleOut(sample=out)

        class _SimulatedWanPipe:
            def __init__(self) -> None:
                self.orig_tr = _HookedTransformer()
                self.transformer: object = self.orig_tr
                self.vae = types.SimpleNamespace(
                    config=types.SimpleNamespace(z_dim=48, in_channels=12),
                    enable_tiling=lambda **kw: None,
                    to=lambda dev: self.vae,
                    decode=lambda lat: types.SimpleNamespace(sample=frames),
                )
                self.text_encoder = types.SimpleNamespace(to=lambda dev: None)
                self.proxy_seen_during_call = False
                self.branch_outputs: list[tuple[np.ndarray, np.ndarray]] = []

            def __call__(self, **kw: object) -> object:
                self.proxy_seen_during_call = isinstance(self.transformer, _StepCacheTransformerProxy)
                n_steps = int(kw["num_inference_steps"])  # type: ignore[arg-type]
                h = np.zeros((1, 4), dtype=np.float32)
                for s in range(n_steps):
                    t_scalar = float(1000 - s * 40)
                    if expand_ts:
                        # Leading frame-0 conditioning tokens are 0; remaining tokens carry t_scalar.
                        ts = _FakeTensorLike(np.array([0.0] * 24 + [t_scalar] * 8, dtype=np.float32))
                    else:
                        ts = _FakeTensorLike(np.array([t_scalar], dtype=np.float32))
                    c_out = self.transformer(  # type: ignore[operator]
                        hidden_states=h,
                        timestep=ts,
                        encoder_hidden_states="cond",
                        return_dict=True,
                    ).sample
                    u_out = self.transformer(  # type: ignore[operator]
                        hidden_states=h,
                        timestep=ts,
                        encoder_hidden_states="uncond",
                        return_dict=True,
                    ).sample
                    self.branch_outputs.append((c_out, u_out))
                    # Assert strict cond/uncond residual isolation on every step (including reused steps!).
                    np.testing.assert_allclose(c_out, h + 10.0)
                    np.testing.assert_allclose(u_out, h - 3.0)
                    h = c_out
                return types.SimpleNamespace(frames=h)

        pipe_obj = _SimulatedWanPipe()
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            ex = NativeDiffusersAVExecutor(
                use_stream=use_stream,
                step_cache_config=StepCacheConfig(every=2, keep_first_steps=2, keep_last_steps=2, total_steps=steps),
                _pipeline_factory=lambda **kw: pipe_obj,
                _video_writer_fn=lambda f, out_p, fps=24.0: (out_p.write_bytes(b"MP4"), len(f))[1],
            )
            rep = ex.execute_diffusion(
                _stub_ir(steps=steps),
                out_dir=Path(td) / "out",
                dry_run=False,
                model_path=gguf,
            )
        return {
            "report": rep,
            "pipe": pipe_obj,
            "inner_calls": inner_calls,
            "hook_events": hook_events,
        }

    def test_20_step_cfg_use_stream_false_and_true_both_record_40_calls(self) -> None:
        # 20 steps, every=2, keep_first=2, keep_last=2 -> 12 computed + 8 reused per branch (24/16 total).
        for use_stream in (False, True):
            for expand_ts in (False, True):
                res = self._run_simulated_cfg_pipe(use_stream=use_stream, steps=20, expand_ts=expand_ts)
                rep = res["report"]
                pipe_obj = res["pipe"]
                inner_calls = res["inner_calls"]
                hook_events = res["hook_events"]
                self.assertEqual(rep.status, "executed_in_process")
                self.assertTrue(pipe_obj.proxy_seen_during_call)
                self.assertIsNone(pipe_obj.transformer)
                tel = rep.artifacts["step_cache_telemetry"]
                self.assertEqual(tel["total_calls"], 40)
                self.assertEqual(rep.metrics["step_cache_total_calls"], 40)
                self.assertEqual(tel["computed_calls"], 24)
                self.assertEqual(tel["reused_calls"], 16)
                self.assertEqual(len(inner_calls), 24)
                if use_stream:
                    self.assertTrue(pipe_obj.orig_tr.stream_hook_installed)
                    self.assertEqual(hook_events.count("stream_hook_pre"), 24)
                    self.assertEqual(hook_events.count("stream_hook_post"), 24)
                else:
                    self.assertEqual(hook_events, [])
                json.dumps(rep.to_dict(), allow_nan=False)

    def test_explicit_cfg_branch_kwarg_and_finally_restore_on_error(self) -> None:
        cache = FixedScheduleStepCache(StepCacheConfig(every=2, keep_first_steps=1, keep_last_steps=1, total_steps=4))
        seen: list[str] = []

        class _Tr:
            def __call__(self, h: np.ndarray, *, timestep: float = 0.0, tag: str = "") -> np.ndarray:
                seen.append(f"{tag}:{timestep}")
                return h + (5.0 if tag == "primary" else -2.0)

            def forward(self, *args: object, **kwargs: object) -> np.ndarray:
                return self.__call__(*args, **kwargs)  # type: ignore[arg-type]

        proxy = _StepCacheTransformerProxy(_Tr(), cache)
        h = np.zeros((2,), dtype=np.float32)
        np.testing.assert_allclose(proxy(h, timestep=100.0, tag="primary", cfg_branch="custom_a"), 5.0)
        np.testing.assert_allclose(proxy(h, timestep=100.0, tag="secondary", cfg_branch="custom_b"), -2.0)
        self.assertEqual(cache.telemetry()["cached_branches"], ["custom_a", "custom_b"])
        self.assertEqual(len(seen), 2)

        # Verify pipe.transformer is restored cleanly even if pipe(...) raises mid-run.
        class _BoomPipe:
            def __init__(self) -> None:
                self.orig_tr = types.SimpleNamespace(config=types.SimpleNamespace(in_channels=48, out_channels=48))
                self.transformer: object = self.orig_tr
                self.vae = types.SimpleNamespace(config=types.SimpleNamespace(z_dim=48, in_channels=12))
                self.text_encoder = types.SimpleNamespace(to=lambda dev: None)
                self.saw_proxy_inside = False

            def __call__(self, **kw: object) -> object:
                self.saw_proxy_inside = isinstance(self.transformer, _StepCacheTransformerProxy)
                raise RuntimeError("boom_inside_pipe")

        boom_pipe = _BoomPipe()
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            ex = NativeDiffusersAVExecutor(_pipeline_factory=lambda **kw: boom_pipe)
            with self.assertRaisesRegex(RuntimeError, "boom_inside_pipe"):
                ex.execute_diffusion(_stub_ir(steps=4), out_dir=Path(td), dry_run=False, model_path=gguf)
        self.assertTrue(boom_pipe.saw_proxy_inside)
        # After finally restore + _unload_dit, transformer is cleanly released (not left as proxy).
        self.assertNotIsInstance(boom_pipe.transformer, _StepCacheTransformerProxy)
        self.assertIsNone(boom_pipe.transformer)


class TestI2VAndPromptPairCache(unittest.TestCase):
    def test_i2v_loads_wan_image_to_video_pipeline_with_expand_timesteps(self) -> None:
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
                return "UNIPC_SCHED"

        class _FakeWanT2VPipe:
            def __init__(self, **kwargs: object) -> None:
                calls.append(("wan_t2v", dict(kwargs)))

        class _FakeWanI2VPipe:
            def __init__(self, **kwargs: object) -> None:
                calls.append(("wan_i2v", dict(kwargs)))
                self.kwargs = kwargs

        class _FakeTok:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                return "TOKENIZER"

        class _FakeUMT5:
            @classmethod
            def from_pretrained(cls, path: str, **kwargs: object) -> object:
                calls.append(("umt5", dict(kwargs)))
                return "UMT5"

        fake_diff = types.SimpleNamespace(
            GGUFQuantizationConfig=_FakeGGUF,
            WanTransformer3DModel=_FakeTransformer,
            AutoencoderKLWan=_FakeVAE,
            UniPCMultistepScheduler=_FakeSched,
            WanPipeline=_FakeWanT2VPipe,
            WanImageToVideoPipeline=_FakeWanI2VPipe,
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
            init_img = Path(td) / "init.png"
            init_img.write_bytes(b"PNG_STUB")

            ex = NativeDiffusersAVExecutor(diffusers_base_path=base)
            with mock.patch.dict(sys.modules, {"diffusers": fake_diff, "transformers": fake_tf}):
                pipe, err = ex._load_diffusers_pipeline(
                    gguf,
                    "wan22_ti2v_5b",
                    fake_torch,
                    init_image_path=init_img,
                )
            self.assertEqual(err, "")
            self.assertIsInstance(pipe, _FakeWanI2VPipe)
            call_map = dict(calls)
            self.assertIn("wan_i2v", call_map)
            self.assertNotIn("wan_t2v", call_map)
            self.assertTrue(call_map["wan_i2v"]["expand_timesteps"])
            self.assertEqual(call_map["transformer"]["config"], str(base))
            self.assertEqual(call_map["transformer"]["subfolder"], "transformer")
            self.assertTrue(call_map["transformer"]["local_files_only"])

            # Verify skip_text_encoder=True never loads UMT5.
            calls.clear()
            with mock.patch.dict(sys.modules, {"diffusers": fake_diff, "transformers": fake_tf}):
                pipe_skip, err_skip = ex._load_diffusers_pipeline(
                    gguf,
                    "wan22_ti2v_5b",
                    fake_torch,
                    init_image_path=init_img,
                    skip_text_encoder=True,
                )
            self.assertEqual(err_skip, "")
            self.assertIsInstance(pipe_skip, _FakeWanI2VPipe)
            skip_map = dict(calls)
            self.assertNotIn("umt5", skip_map)
            self.assertIsNone(skip_map["wan_i2v"]["text_encoder"])

    def test_execute_diffusion_i2v_passes_pil_rgb_and_records_mode(self) -> None:
        captured: dict[str, object] = {}
        frames = [np.zeros((8, 12, 3), dtype=np.uint8)]

        class _FakePILImageObj:
            def __enter__(self) -> "_FakePILImageObj":
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def convert(self, mode: str) -> str:
                captured["converted_mode"] = mode
                return f"PIL_{mode}"

        fake_pil_image_mod = types.SimpleNamespace(open=lambda p: (captured.setdefault("opened_path", str(p)), _FakePILImageObj())[1])
        fake_pil_pkg = types.SimpleNamespace(Image=fake_pil_image_mod)

        class _I2VPipe:
            def __init__(self) -> None:
                self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(in_channels=48, out_channels=48))
                self.vae = types.SimpleNamespace(
                    config=types.SimpleNamespace(z_dim=48, in_channels=12),
                    enable_tiling=lambda **kw: None,
                    to=lambda dev: self.vae,
                    decode=lambda lat: types.SimpleNamespace(sample=frames),
                )
                self.text_encoder = types.SimpleNamespace(to=lambda dev: None)

            def __call__(self, image: object = None, **kw: object) -> object:
                captured["pipe_image"] = image
                return types.SimpleNamespace(frames="LAT")

        ir = _stub_ir(steps=2)
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            init_img = Path(td) / "start.png"
            init_img.write_bytes(b"PNG")
            ex = NativeDiffusersAVExecutor(
                _pipeline_factory=lambda **kw: (captured.setdefault("fac_init_image", kw.get("init_image_path")), _I2VPipe())[1],
                _video_writer_fn=lambda f, out_p, fps=24.0: (out_p.write_bytes(b"MP4"), len(f))[1],
            )
            with mock.patch.dict(sys.modules, {"PIL": fake_pil_pkg, "PIL.Image": fake_pil_image_mod}):
                rep = ex.execute_diffusion(
                    ir,
                    out_dir=Path(td) / "out",
                    dry_run=False,
                    model_path=gguf,
                    init_image_path=init_img,
                )
            self.assertEqual(rep.status, "executed_in_process")
            self.assertEqual(rep.artifacts["mode"], "i2v")
            self.assertEqual(rep.metrics["mode"], "i2v")
            self.assertEqual(rep.artifacts["init_image_path"], str(init_img))
            self.assertEqual(rep.metrics["init_image_path"], str(init_img))
            self.assertEqual(captured["opened_path"], str(init_img))
            self.assertEqual(captured["converted_mode"], "RGB")
            self.assertEqual(captured["pipe_image"], "PIL_RGB")
            self.assertEqual(captured["fac_init_image"], str(init_img))

            # Missing init_image_path returns honest blocked_dependency.
            miss_rep = ex.execute_diffusion(
                ir,
                out_dir=Path(td) / "out2",
                dry_run=False,
                model_path=gguf,
                init_image_path=Path(td) / "nope.png",
            )
            self.assertEqual(miss_rep.status, "blocked_dependency")
            self.assertIn("init_image_not_found", miss_rep.error)

            # T2V default records mode="t2v".
            dry_t2v = ex.execute_diffusion(ir, dry_run=True, model_path=gguf)
            self.assertEqual(dry_t2v.artifacts["mode"], "t2v")
            self.assertEqual(dry_t2v.metrics["mode"], "t2v")
            self.assertEqual(dry_t2v.artifacts["init_image_path"], "")

            with self.assertRaises(ExternalServiceForbiddenError):
                ex.execute_diffusion(ir, dry_run=True, init_image_path="http://127.0.0.1:8188/init.png")
            json.dumps(rep.to_dict(), allow_nan=False)

    def test_prompt_pair_pt_cache_miss_atomic_save_and_weights_only_hit(self) -> None:
        frames = [np.zeros((8, 12, 3), dtype=np.uint8)]
        torch_calls: list[tuple[str, dict[str, object]]] = []
        encode_calls: list[str] = []
        factory_skip_flags: list[bool] = []
        received_embeds: list[tuple[object, object]] = []

        def _fake_save(obj: object, path: str) -> None:
            torch_calls.append(("save", {"path": path}))
            Path(path).write_bytes(pickle.dumps(obj))

        def _fake_load(path: str, *, map_location: str = "cpu", weights_only: bool = False) -> object:
            torch_calls.append(("load", {"path": path, "map_location": map_location, "weights_only": weights_only}))
            self.assertTrue(weights_only)
            self.assertEqual(map_location, "cpu")
            return pickle.loads(Path(path).read_bytes())

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            save=_fake_save,
            load=_fake_load,
        )

        class _CachePipe:
            def __init__(self, *, skip_text_encoder: bool = False) -> None:
                self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(in_channels=48, out_channels=48))
                self.vae = types.SimpleNamespace(
                    config=types.SimpleNamespace(z_dim=48, in_channels=12),
                    enable_tiling=lambda **kw: None,
                    to=lambda dev: self.vae,
                    decode=lambda lat: types.SimpleNamespace(sample=frames),
                )
                self.text_encoder = None if skip_text_encoder else types.SimpleNamespace(to=lambda dev: None)

            def encode_prompt(self, prompt: str, negative_prompt: str = "", **kw: object) -> tuple[np.ndarray, np.ndarray]:
                encode_calls.append(prompt)
                return (np.full((1, 4), 2.5, dtype=np.float32), np.full((1, 4), -0.5, dtype=np.float32))

            def __call__(self, prompt_embeds: object = None, negative_prompt_embeds: object = None, **kw: object) -> object:
                received_embeds.append((prompt_embeds, negative_prompt_embeds))
                return types.SimpleNamespace(frames="LAT")

        def _fac(**kw: object) -> _CachePipe:
            sk = bool(kw.get("skip_text_encoder", False))
            factory_skip_flags.append(sk)
            return _CachePipe(skip_text_encoder=sk)

        ir = _stub_ir(steps=2)
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            cache_dir = Path(td) / "prompt_cache"
            ex = NativeDiffusersAVExecutor(
                prompt_cache_dir=cache_dir,
                _pipeline_factory=_fac,
                _video_writer_fn=lambda f, out_p, fps=24.0: (out_p.write_bytes(b"MP4"), len(f))[1],
            )
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                rep_miss = ex.execute_diffusion(ir, out_dir=Path(td) / "run1", dry_run=False, model_path=gguf)
                rep_hit = ex.execute_diffusion(ir, out_dir=Path(td) / "run2", dry_run=False, model_path=gguf)

            expected_key = compute_prompt_pair_cache_key(
                rep_miss.artifacts["compiled_prompt"],
                rep_miss.artifacts["negative_prompt"],
                encoder_revision=gguf.name,
                max_length=512,
                dtype="bfloat16",
            )
            expected_file = cache_dir / f"{expected_key}.pt"
            self.assertTrue(expected_file.is_file())
            self.assertEqual(list(cache_dir.glob("*.tmp")), [])

            self.assertFalse(rep_miss.artifacts["prompt_cache_hit"])
            self.assertFalse(rep_miss.metrics["prompt_cache_hit"])
            self.assertEqual(rep_miss.artifacts["prompt_cache_path"], str(expected_file))
            self.assertEqual(rep_miss.metrics["prompt_cache_path"], str(expected_file))

            self.assertTrue(rep_hit.artifacts["prompt_cache_hit"])
            self.assertTrue(rep_hit.metrics["prompt_cache_hit"])
            self.assertTrue(rep_hit.artifacts["text_encoder_unloaded"])
            self.assertEqual(rep_hit.artifacts["prompt_cache_path"], str(expected_file))
            self.assertEqual(rep_hit.metrics["prompt_cache_path"], str(expected_file))

            self.assertEqual(factory_skip_flags, [False, True])
            self.assertEqual(len(encode_calls), 1)
            np.testing.assert_allclose(received_embeds[1][0], np.full((1, 4), 2.5, dtype=np.float32))
            np.testing.assert_allclose(received_embeds[1][1], np.full((1, 4), -0.5, dtype=np.float32))

            # Corrupt cache file falls back cleanly to miss and rewrites atomically.
            expected_file.write_bytes(b"NOT_A_VALID_PICKLE")
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                rep_recover = ex.execute_diffusion(ir, out_dir=Path(td) / "run3", dry_run=False, model_path=gguf)
            self.assertFalse(rep_recover.artifacts["prompt_cache_hit"])
            self.assertEqual(len(encode_calls), 2)
            self.assertEqual(list(cache_dir.glob("*.tmp")), [])
            json.dumps(rep_hit.to_dict(), allow_nan=False)

            with self.assertRaises(ExternalServiceForbiddenError):
                NativeDiffusersAVExecutor(prompt_cache_dir="http://127.0.0.1:8188/cache")


class TestUpscaleStaticFrameOffsetTieBreaker(unittest.TestCase):
    def test_near_static_clip_with_jitter_reports_zero_offset(self) -> None:
        rng = np.random.default_rng(123)
        base = np.linspace(40.0, 210.0, 64, dtype=np.float32)[None, :]
        base = np.broadcast_to(base, (36, 64)).copy()
        # Simulate R21-001: tiny drift (pair_mad ~ 1.4 < 2.5) + slight neural/grain correlation jitter.
        src = [np.clip(base + rng.normal(0.0, 0.9, size=base.shape), 0, 255).astype(np.uint8) for _ in range(17)]
        out = [np.clip(src[i].astype(np.float32) + rng.normal(0.0, 0.8, size=base.shape), 0, 255).astype(np.uint8) for i in range(17)]
        # Perturb frame 6 output slightly closer to src[8] by ~0.0005 corr (simulating R21-001 false positive).
        out[6] = np.clip(0.55 * src[6].astype(np.float32) + 0.45 * src[8].astype(np.float32), 0, 255).astype(np.uint8)
        self.assertEqual(_estimate_max_frame_offset(src, out), 0)

    def test_real_shifted_moving_clip_detects_exact_offset(self) -> None:
        def _moving_bar_frames(n: int = 16) -> list[np.ndarray]:
            arrs: list[np.ndarray] = []
            for i in range(n):
                img = np.full((36, 64), 30, dtype=np.uint8)
                x0 = (i * 4) % 52
                img[6:30, x0 : x0 + 12] = 220
                arrs.append(img)
            return arrs

        src = _moving_bar_frames(16)
        self.assertEqual(_estimate_max_frame_offset(src, src), 0)
        for shift in (1, 2, 3):
            out_pos = [src[min(len(src) - 1, i + shift)] for i in range(len(src))]
            self.assertEqual(_estimate_max_frame_offset(src, out_pos), shift, f"shift=+{shift}")
            out_neg = [src[max(0, i - shift)] for i in range(len(src))]
            self.assertEqual(_estimate_max_frame_offset(src, out_neg), shift, f"shift=-{shift}")

    def test_tiny_high_contrast_object_shift_still_detected(self) -> None:
        src: list[np.ndarray] = []
        for i in range(10):
            img = np.zeros((36, 64), dtype=np.uint8)
            x0 = i * 5
            img[16:20, x0 : x0 + 4] = 255
            src.append(img)
        # Tiny moving dot keeps pair_mad < 2.5, yet corr(d=2) >> corr(0) + 0.05.
        out = [src[min(len(src) - 1, i + 2)] for i in range(len(src))]
        self.assertEqual(_estimate_max_frame_offset(src, out), 2)


class TestStoryRoomAliasesAndSilentBeats(unittest.TestCase):
    def test_accepts_all_text_aliases_and_silent_beat(self) -> None:
        payload = json.dumps(
            {
                "dialogue_lines": [
                    {"block_index": 0, "speaker": "clockmaker", "text": "表针动了。"},
                    {"block_index": 1, "speaker": "clockmaker", "text": ""},  # R21-001 silent beat
                    {"block_index": 2, "speaker": "clockmaker", "line": "先听声音。"},
                    {"block_index": 3, "speaker": "clockmaker", "content": "窗外静了。"},
                    {"block_index": 4, "speaker": "clockmaker", "speech": "别急着合盖。"},
                    {"block_index": 5, "speaker": "clockmaker", "dialogue_zh": "这声很准。"},
                    {"block_index": 6, "speaker": "clockmaker", "utterance": "就这样吧。"},
                ],
                "foley_cues": [],
                "ma_pockets": [],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        res = request_live_scene_craft_payload(
            _MockLiveWriter(payload),
            "老钟表匠听怀表走动",
            block_count=7,
            total_duration_s=20.0,
        )
        self.assertEqual(res["source"], "live_local_writer")
        self.assertTrue(res["schema_valid"])
        self.assertTrue(res["anti_ai_valid"])
        self.assertEqual(len(res["dialogue_lines"]), 7)
        self.assertEqual(res["dialogue_lines"][0]["text"], "表针动了。")
        self.assertFalse(res["dialogue_lines"][0]["is_silent_beat"])
        self.assertEqual(res["dialogue_lines"][1]["text"], "")
        self.assertTrue(res["dialogue_lines"][1]["is_silent_beat"])
        self.assertEqual(
            [ln["text"] for ln in res["dialogue_lines"][2:]],
            ["先听声音。", "窗外静了。", "别急着合盖。", "这声很准。", "就这样吧。"],
        )
        for alias in ("line", "content", "speech", "dialogue_zh", "utterance"):
            self.assertTrue(any(f".{alias}->text" in entry for entry in res["aliases_used"]), alias)
        json.dumps(res, ensure_ascii=False, allow_nan=False)

    def test_empty_string_beat_allowed_with_spoken_line_but_all_empty_rejected(self) -> None:
        mixed_str = json.dumps(
            {
                "dialogue_lines": ["", "这表走稳了。"],
                "foley_cues": [],
                "ma_pockets": [],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        ok = request_live_scene_craft_payload(
            _MockLiveWriter(mixed_str),
            "老钟表匠修表",
            block_count=2,
            total_duration_s=10.0,
        )
        self.assertEqual(ok["source"], "live_local_writer")
        self.assertTrue(ok["dialogue_lines"][0]["is_silent_beat"])
        self.assertEqual(ok["dialogue_lines"][1]["text"], "这表走稳了。")

        all_silent = json.dumps(
            {
                "dialogue_lines": [
                    {"block_index": 0, "speaker": "clockmaker", "text": ""},
                    {"block_index": 1, "speaker": "clockmaker", "content": "   "},
                ],
                "foley_cues": [],
                "ma_pockets": [],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        bad = request_live_scene_craft_payload(
            _MockLiveWriter(all_silent),
            "老钟表匠修表",
            block_count=2,
            total_duration_s=10.0,
        )
        self.assertEqual(bad["source"], "deterministic_fallback")
        self.assertFalse(bad["schema_valid"])
        self.assertIn("dialogue_lines_require_at_least_one_non_empty_line", bad["errors"])

        # Anti-AI slop still caught when paired with a silent beat.
        silent_plus_slop = json.dumps(
            {
                "dialogue_lines": [
                    {"block_index": 0, "text": ""},
                    {"block_index": 1, "dialogue_zh": "仿佛时间凝固了，综上所述。"},
                ],
                "foley_cues": [],
                "ma_pockets": [],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        slop_res = request_live_scene_craft_payload(
            _MockLiveWriter(silent_plus_slop),
            "老钟表匠修表",
            block_count=2,
            total_duration_s=10.0,
        )
        self.assertEqual(slop_res["source"], "deterministic_fallback")
        self.assertFalse(slop_res["anti_ai_valid"])


class TestWaveJCoreHygiene(unittest.TestCase):
    def test_utf8_lf_no_banned_imports_and_allow_nan_false(self) -> None:
        for rel in _WAVE_J_CORE_FILES:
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

    def test_clean_subprocess_import(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.runtime.av_diffusion, "
            "koma_h3.satsuei.canonical_upscale, "
            "koma_h3.wish_brain._story_room_runner; "
            "banned = ('torch', 'diffusers', 'PIL', 'cv2', 'voxcpm', 'qwen_tts', 'soundfile', 'transformers', 'onnxruntime'); "
            "bad = [m for m in banned if m in sys.modules]; "
            "assert not bad, bad; print('WAVE_J_CORE_CLEAN_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("WAVE_J_CORE_CLEAN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
