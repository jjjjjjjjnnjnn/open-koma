"""Wave J (v1.0.0-rc1) R22-001 real-hardware regression suite.

Covers two bugs found only on the RTX 5060 8 GB `use_stream=True` run:
1. `FixedScheduleStepCache.step` subtracted a CPU-resident `hidden_states` from a
   CUDA-resident transformer output (`cuda:0` vs `cpu`).
2. `DiffusionPipeline._execution_device` skipped the `_StepCacheTransformerProxy`
   (not an `nn.Module`), so latents/timesteps were allocated on CPU.

Pure CPU + NumPy, zero network, zero top-level torch/diffusers/PIL/cv2 imports.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.runtime.native_av_diffusion import NativeDiffusersAVExecutor  # noqa: E402
from koma_h3.runtime.step_cache import FixedScheduleStepCache, StepCacheConfig  # noqa: E402


class _DevTensor:
    """Duck-typed tensor tagged with a device; arithmetic across devices raises like torch."""

    def __init__(self, arr: np.ndarray, device: str, dtype: str = "bf16") -> None:
        self.arr = np.asarray(arr, dtype=np.float32)
        self.device = device
        self.dtype = dtype
        self.to_calls: list[dict[str, str]] = []

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.arr.shape)

    def _check(self, other: "_DevTensor") -> None:
        if other.device != self.device:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found {self.device} and {other.device}"
            )

    def __sub__(self, other: "_DevTensor") -> "_DevTensor":
        self._check(other)
        return _DevTensor(self.arr - other.arr, self.device, self.dtype)

    def __add__(self, other: "_DevTensor") -> "_DevTensor":
        self._check(other)
        return _DevTensor(self.arr + other.arr, self.device, self.dtype)

    def detach(self) -> "_DevTensor":
        return self

    def to(self, device: str | None = None, dtype: str | None = None) -> "_DevTensor":
        self.to_calls.append({"device": str(device), "dtype": str(dtype)})
        return _DevTensor(self.arr, device or self.device, dtype or self.dtype)


class TestStepCacheCrossDeviceAlignment(unittest.TestCase):
    def test_compute_and_reuse_align_cpu_hidden_to_cuda_output(self) -> None:
        cache = FixedScheduleStepCache(StepCacheConfig(every=2, keep_first_steps=1, keep_last_steps=0, total_steps=4))
        h_cpu = _DevTensor(np.zeros((1, 4)), "cpu", "f32")

        def _compute_on_cuda(h: _DevTensor) -> _DevTensor:
            # Group-offload hook moves the block input to CUDA internally; output lands on CUDA.
            return _DevTensor(h.arr + 5.0, "cuda:0", "bf16")

        out0 = cache.step(0, _compute_on_cuda, h_cpu, branch="cond")
        self.assertEqual(out0.device, "cuda:0")
        out1 = cache.step(1, _compute_on_cuda, h_cpu, branch="cond")
        tel = cache.telemetry()
        self.assertEqual(tel["total_calls"], 2)
        self.assertGreaterEqual(tel["computed_calls"], 1)
        self.assertEqual(out1.device, "cuda:0")
        np.testing.assert_allclose(out1.arr, np.full((1, 4), 5.0))

    def test_same_device_numpy_path_unchanged(self) -> None:
        cache = FixedScheduleStepCache(StepCacheConfig(every=2, keep_first_steps=1, keep_last_steps=0, total_steps=4))
        h = np.zeros((2, 3), dtype=np.float32)
        out0 = cache.step(0, lambda x: x + 2.0, h, branch="cond")
        out1 = cache.step(1, lambda x: x + 2.0, h, branch="cond")
        np.testing.assert_allclose(out0, h + 2.0)
        np.testing.assert_allclose(out1, h + 2.0)


class _RealModuleMarker:
    """Stands in for `torch.nn.Module`: only this type exposes the group-offload onload device."""

    def __init__(self) -> None:
        self.config = types.SimpleNamespace(in_channels=48, out_channels=48)
        self.dtype = "bf16"

    def enable_group_offload(self, **kw: object) -> None:
        self.onload_device = str(kw.get("onload_device", "cuda"))

    def __call__(self, hidden_states: np.ndarray, *, timestep: object = None, encoder_hidden_states: str = "cond", return_dict: bool = True) -> object:
        return (hidden_states + 1.0,)

    forward = __call__


class _DeviceProbingPipe:
    """Mimics diffusers: `_execution_device` only inspects real modules among components."""

    def __init__(self) -> None:
        self.real_tr = _RealModuleMarker()
        self.transformer: object = self.real_tr
        self.vae = types.SimpleNamespace(
            config=types.SimpleNamespace(z_dim=48, in_channels=12),
            enable_tiling=lambda **kw: None,
            to=lambda dev: self.vae,
            decode=lambda lat: types.SimpleNamespace(sample=[np.zeros((8, 12, 3), dtype=np.uint8)]),
        )
        self.text_encoder = types.SimpleNamespace(to=lambda dev: None)
        self.devices_seen: list[str] = []
        self.class_name_seen = ""

    @property
    def _execution_device(self) -> str:
        tr = self.transformer
        if isinstance(tr, _RealModuleMarker) and hasattr(tr, "onload_device"):
            return "cuda:0"
        return "cpu"

    def __call__(self, **kw: object) -> object:
        self.devices_seen.append(self._execution_device)
        self.class_name_seen = type(self).__name__
        h = np.zeros((1, 4), dtype=np.float32)
        for s in range(int(kw["num_inference_steps"])):  # type: ignore[arg-type]
            ts = np.array([1000.0 - 50.0 * s], dtype=np.float32)
            h = self.transformer(hidden_states=h, timestep=ts, encoder_hidden_states="cond", return_dict=False)[0]  # type: ignore[operator]
            self.transformer(hidden_states=h, timestep=ts, encoder_hidden_states="uncond", return_dict=False)  # type: ignore[operator]
        return types.SimpleNamespace(frames=h)


class TestPinnedExecutionDeviceUnderProxy(unittest.TestCase):
    def test_execution_device_stays_cuda_while_proxy_installed_and_class_restored(self) -> None:
        pipe = _DeviceProbingPipe()
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            ex = NativeDiffusersAVExecutor(
                use_stream=True,
                step_cache_config=StepCacheConfig(every=2, keep_first_steps=2, keep_last_steps=2, total_steps=8),
                _pipeline_factory=lambda **kw: pipe,
                _video_writer_fn=lambda f, out_p, fps=24.0: (out_p.write_bytes(b"MP4"), len(f))[1],
            )
            ir = types.SimpleNamespace(
                width=64,
                height=32,
                steps=8,
                physical_concept="rooftop at sunset",
                blocks=[types.SimpleNamespace(frame_count=9, fps=24, dialogue_zh="")],
            )
            rep = ex.execute_diffusion(ir, out_dir=Path(td) / "out", dry_run=False, model_path=gguf)
        self.assertEqual(rep.status, "executed_in_process")
        self.assertEqual(pipe.devices_seen, ["cuda:0"])
        self.assertEqual(pipe.class_name_seen, "_DeviceProbingPipe")
        self.assertIs(type(pipe), _DeviceProbingPipe)
        self.assertEqual(rep.metrics["step_cache_total_calls"], 16)


class _FakeVAE:
    def __init__(self) -> None:
        self.config = types.SimpleNamespace(z_dim=48, in_channels=12)
        self.device = "cpu"
        self.moves: list[str] = []
        self.encode_devices: list[str] = []

    def enable_tiling(self, **kw: object) -> None:
        return None

    def to(self, dev: object) -> "_FakeVAE":
        self.device = str(dev)
        self.moves.append(self.device)
        return self

    def encode(self, x: object) -> str:
        x_dev = str(getattr(x, "device", "cpu"))
        if x_dev != self.device:
            raise RuntimeError("Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same")
        self.encode_devices.append(self.device)
        return "latent_condition"

    def decode(self, lat: object) -> object:
        return types.SimpleNamespace(sample=[np.zeros((8, 12, 3), dtype=np.uint8)])


class _I2VEncodingPipe(_DeviceProbingPipe):
    def __init__(self) -> None:
        super().__init__()
        self.vae = _FakeVAE()
        self.got_image = False

    def __call__(self, **kw: object) -> object:
        self.got_image = "image" in kw
        # diffusers WanImageToVideoPipeline.prepare_latents encodes the init image on the execution device.
        self.vae.encode(types.SimpleNamespace(device=self._execution_device))
        return super().__call__(**kw)


class TestI2VEncodeWhileVaeParked(unittest.TestCase):
    def test_init_image_encode_borrows_cuda_then_reparks_vae(self) -> None:
        try:
            from PIL import Image  # noqa: F401
        except Exception:  # pragma: no cover - Pillow absent
            self.skipTest("Pillow not installed")
        from PIL import Image

        pipe = _I2VEncodingPipe()
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            init_png = Path(td) / "init.png"
            Image.new("RGB", (16, 8), (200, 120, 60)).save(init_png)
            ex = NativeDiffusersAVExecutor(
                use_stream=True,
                step_cache_config=StepCacheConfig(every=2, keep_first_steps=2, keep_last_steps=2, total_steps=6),
                _pipeline_factory=lambda **kw: pipe,
                _video_writer_fn=lambda f, out_p, fps=24.0: (out_p.write_bytes(b"MP4"), len(f))[1],
            )
            ir = types.SimpleNamespace(
                width=64,
                height=32,
                steps=6,
                physical_concept="rooftop at sunset",
                blocks=[types.SimpleNamespace(frame_count=9, fps=24, dialogue_zh="")],
            )
            rep = ex.execute_diffusion(ir, out_dir=Path(td) / "out", dry_run=False, model_path=gguf, init_image_path=init_png)
        self.assertEqual(rep.status, "executed_in_process")
        self.assertEqual(rep.metrics["mode"], "i2v")
        self.assertTrue(pipe.got_image)
        self.assertEqual(pipe.vae.encode_devices, ["cuda:0"])
        idx = pipe.vae.moves.index("cuda:0")
        self.assertEqual(pipe.vae.moves[idx + 1], "cpu")
        self.assertNotIn("encode", pipe.vae.__dict__)


class TestVoxCPM2SeedDetection(unittest.TestCase):
    """voxcpm 2.0.3 `VoxCPM.generate(*args, **kwargs)` forwards to `_generate`, which has no `seed`."""

    def test_worker_inspects_real_generate_target_not_kwargs_facade(self) -> None:
        import inspect

        from koma_h3.runtime import native_executors as ne

        code = ne._VOXCPM2_WORKER_CODE
        self.assertIn("getattr(model, '_generate', None) or model.generate", code)
        self.assertNotIn("VAR_KEYWORD", code)

        class _FakeVoxCPM:
            def generate(self, *args: object, **kwargs: object) -> object:
                return self._generate(*args, **kwargs)

            def _generate(self, text: str, cfg_value: float = 2.0, inference_timesteps: int = 10) -> str:
                return text

        model = _FakeVoxCPM()
        sig = inspect.signature(getattr(model, "_generate", None) or model.generate)
        self.assertNotIn("seed", sig.parameters)
        src = inspect.getsource(ne)
        self.assertIn('_inspect.signature(getattr(model, "_generate", None) or model.generate)', src)


if __name__ == "__main__":
    unittest.main()
