"""Phase 3 tests: Blackwell residency, safe attention, FSC cache, sparsity, ND-03 & splits.

Pure CPU + NumPy, zero network, zero top-level heavy ML imports.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.harness.conformal_seed_pruner import (
    AuditedStoppingGate,
    DualThresholdConformalPruner,
    verify_stop_receipt,
)
from koma_h3.harness.latent_pruner_bridge import (
    LatentPrunerBridge,
    compute_draft_forcing_cdf_rmse,
    compute_genrm_velocity_error_delta,
)
from koma_h3.runtime.attn_policy import (
    evaluate_attention_quality_gate,
    resolve_attention_policy,
)
from koma_h3.runtime.av_diffusion import _offload_module, _unload_dit_module
from koma_h3.runtime.backend_registry import DEFAULT_BACKEND_REGISTRY
from koma_h3.runtime.fsc_step_cache import FSCCacheConfig, FrequencyStepCache
from koma_h3.runtime.memory_orchestrator import build_three_stage_plan
from koma_h3.runtime.native_av_diffusion import NativeDiffusersAVExecutor
from koma_h3.runtime.native_engine import NativeFilmEngine
from koma_h3.runtime.native_vram_stage import VRAMStageGuard
from koma_h3.runtime.residency_guard import (
    DEFAULT_VRAM_CAP_MIB,
    RTX5060_TOTAL_VRAM_MIB,
    ResidencyGuardConfig,
    ResidencyViolationError,
    SingleModelResidencyGuard,
    assert_safe_d2h_transfer,
    preflight_lm_studio_vram,
)
from koma_h3.runtime.sparse_exempt import (
    assert_dense_exempt,
    build_dense_exempt_plan,
    build_token_dense_mask,
)
from koma_h3.runtime.speed_patches import (
    AudioProtectedCacheSpec,
    build_speed_patch_bundle,
    compute_packed_prefix_exempt_bounds,
    validate_sparse_exemption_bundle,
)
from koma_h3.runtime.step_cache import FixedScheduleStepCache, StepCacheConfig, create_step_cache

_BANNED_TOP_LEVEL = frozenset({
    "torch",
    "scipy",
    "cv2",
    "PIL",
    "onnxruntime",
    "diffusers",
    "transformers",
})
_SA3_TOK = "sageattn3" + "_blackwell"
_FP4_MOD_TOK = "wan_FP4" + "_Modifications"
_VS_TOK = "video" + "_" + "studio"

_LOC_CAPS: dict[str, int] = {
    "koma_h3/runtime/residency_guard.py": 280,
    "koma_h3/runtime/attn_policy.py": 220,
    "koma_h3/runtime/fsc_step_cache.py": 260,
    "koma_h3/runtime/sparse_exempt.py": 220,
    "koma_h3/harness/latent_pruner_bridge.py": 200,
    "koma_h3/runtime/step_cache.py": 500,
    "koma_h3/runtime/speed_patches.py": 300,
    "koma_h3/runtime/native_vram_stage.py": 480,
    "koma_h3/runtime/_vram_probes.py": 480,
    "koma_h3/runtime/_vram_records.py": 480,
    "koma_h3/runtime/memory_orchestrator.py": 480,
    "koma_h3/runtime/_mem_probes.py": 480,
    "koma_h3/runtime/_mem_render.py": 480,
    "koma_h3/runtime/backend_registry.py": 480,
    "koma_h3/runtime/_registry_types.py": 480,
    "koma_h3/runtime/_registry_dispatch.py": 480,
    "koma_h3/runtime/native_engine.py": 480,
    "koma_h3/runtime/_engine_plan.py": 480,
    "koma_h3/runtime/_engine_gates.py": 480,
    "koma_h3/runtime/native_av_diffusion.py": 220,
    "koma_h3/runtime/av_diffusion/__init__.py": 220,
    "koma_h3/runtime/av_diffusion/utils.py": 480,
    "koma_h3/runtime/av_diffusion/media.py": 480,
    "koma_h3/runtime/av_diffusion/proxy.py": 480,
    "koma_h3/runtime/av_diffusion/discovery.py": 480,
    "koma_h3/runtime/av_diffusion/stages.py": 480,
    "koma_h3/runtime/av_diffusion/executor.py": 480,
}


def _stub_ir(steps: int = 4) -> types.SimpleNamespace:
    blk = types.SimpleNamespace(
        block_id="b0",
        index=0,
        role="hook",
        duration_s=1.0,
        frame_count=9,
        fps=24,
        camera_framing="MS",
        focal_length_mm=35,
        speaker_id="s0",
        emotion="calm",
        dialogue_zh="",
        ref_audio="",
        acting_route={},
        negative_prompt_safe="blur",
        transition_out="hard_cut",
    )
    return types.SimpleNamespace(
        width=64,
        height=64,
        steps=steps,
        physical_concept="lantern lit alley",
        blocks=(blk,),
    )


class TestResidencyGuard(unittest.TestCase):
    def test_cap_flags_d2h_ban_and_turn_taking(self) -> None:
        cfg = ResidencyGuardConfig()
        self.assertEqual(DEFAULT_VRAM_CAP_MIB, 7800)
        self.assertEqual(cfg.default_vram_cap_mib, 7800)
        self.assertLess(cfg.default_vram_cap_mib, RTX5060_TOTAL_VRAM_MIB)
        self.assertEqual(cfg.launch_flags(), ["--lowvram", "--disable-pinned-memory"])
        with self.assertRaises(ValueError):
            ResidencyGuardConfig(default_vram_cap_mib=8200)
        with self.assertRaises(ValueError):
            ResidencyGuardConfig(max_resident_heavy_models=2)
        with self.assertRaises(ValueError):
            assert_safe_d2h_transfer(non_blocking=True)
        assert_safe_d2h_transfer(non_blocking=False)

        snap = {"nvml_total_mib": 8151.0, "nvml_used_mib": 1200.0, "nvml_free_mib": 6951.0, "host_available_mib": 16000.0}
        guard = SingleModelResidencyGuard(cfg, probe_fn=lambda: snap)
        unloaded: list[str] = []
        with guard.hold("dit_model", est_vram_mib=5800.0, unload_fn=lambda: unloaded.append("dit_model")):
            self.assertEqual(guard.active_model, "dit_model")
            guard.record_op("denoise_step_0")
            with self.assertRaises(ResidencyViolationError):
                guard.acquire("text_encoder", est_vram_mib=1000.0)
            with self.assertRaises(ValueError):
                guard.record_op("bad_d2h", d2h_non_blocking=True)
        self.assertEqual(unloaded, ["dit_model"])
        self.assertIsNone(guard.active_model)
        self.assertEqual(guard.summary()["op_count"], 3)

        # Unload error MUST surface (never silenced).
        def _fail_unload() -> None:
            raise OSError("stuck_cuda_handle")

        with self.assertRaises(ResidencyViolationError):
            with guard.hold("stuck_model", est_vram_mib=1000.0, unload_fn=_fail_unload):
                pass
        self.assertEqual(guard.summary()["unload_error_count"], 1)

    def test_lm_studio_preflight(self) -> None:
        bad = preflight_lm_studio_vram(
            gpu_probe_fn=lambda: {"nvml_total_mib": 8151.0, "nvml_used_mib": 5400.0, "nvml_free_mib": 2751.0},
            lm_studio_detected_fn=lambda: True,
            required_stage_mib=4500.0,
        )
        self.assertFalse(bad["ok"])
        self.assertIn("lm_studio_resident_detected", bad["conflicts"])
        self.assertEqual(bad["recommended_action"], "unload_lm_studio_before_stage")

        ok = preflight_lm_studio_vram(
            gpu_probe_fn=lambda: {"nvml_total_mib": 8151.0, "nvml_used_mib": 400.0, "nvml_free_mib": 7751.0},
            lm_studio_detected_fn=lambda: False,
            required_stage_mib=4500.0,
        )
        self.assertTrue(ok["ok"])
        json.dumps(ok, allow_nan=False)


class TestAttentionPolicy(unittest.TestCase):
    def test_bans_unsafe_backends_and_gates_experimental_sm120(self) -> None:
        with self.assertRaises(ValueError):
            resolve_attention_policy(_SA3_TOK)
        with self.assertRaises(ValueError):
            resolve_attention_policy("sdpa", quant_mod=_FP4_MOD_TOK)

        auto_sa2 = resolve_attention_policy("auto", sage_available=True)
        self.assertEqual(auto_sa2["selected"]["backend_id"], "sage_attention_2_auto")
        self.assertEqual(auto_sa2["fallback_chain"], ["sdpa", "see_attn_kernel_free"])
        auto_sdpa = resolve_attention_policy("auto", sage_available=False)
        self.assertEqual(auto_sdpa["selected"]["backend_id"], "sdpa")

        for exp in ("zen_attention_nvfp4_kv", "subit_kv"):
            with self.assertRaises(ValueError):
                resolve_attention_policy(exp)
            with self.assertRaises(ValueError):
                resolve_attention_policy(exp, opt_in_experimental=True, benchmark_ssim=0.95, benchmark_lpips=0.02)
            with self.assertRaises(ValueError):
                resolve_attention_policy(exp, opt_in_experimental=True, benchmark_ssim=0.98, benchmark_lpips=0.06)
            ok = resolve_attention_policy(exp, opt_in_experimental=True, benchmark_ssim=0.97, benchmark_lpips=0.03)
            self.assertEqual(ok["selected"]["license_id"], "Apache-2.0")
            self.assertTrue(ok["quality_gate"]["passed"])
            json.dumps(ok, allow_nan=False)

        self.assertFalse(evaluate_attention_quality_gate(float("nan"), 0.01)["passed"])


class TestFSCStepCacheAndSparsity(unittest.TestCase):
    def test_fsc_sync_anchors_freq_repair_and_age_repair(self) -> None:
        cfg = FSCCacheConfig(
            total_steps=16,
            every=2,
            keep_first_steps=2,
            keep_last_steps=2,
            sync_anchor_interval=5,
            max_cache_age=2,
            high_freq_ratio_threshold=0.25,
            drift_threshold=0.20,
        )
        cache = create_step_cache(fsc_config=cfg, expert_switch_step=10, post_switch_warmup_steps=2)
        self.assertIsInstance(cache, FrequencyStepCache)
        self.assertEqual(cache.plan_anchor_steps(), [2, 7, 12])

        # Smooth low-frequency signal allows reuse; alternating high-frequency signal forces freq_repair.
        smooth = np.ones((64,), dtype=np.float32) * 2.0
        high_freq = np.array([2.0 if i % 2 == 0 else -2.0 for i in range(64)], dtype=np.float32)
        calls: list[int] = []

        def _fn(x: np.ndarray) -> np.ndarray:
            calls.append(1)
            return x + 1.0

        for idx in (0, 1, 2, 3, 4, 5, 6, 7):
            inp = high_freq if idx == 3 else smooth
            cache.step(idx, _fn, inp)

        tel = cache.telemetry()
        self.assertGreaterEqual(tel["sync_anchor_calls"], 2)
        self.assertGreaterEqual(tel["freq_repairs"], 1)
        self.assertIsInstance(create_step_cache(StepCacheConfig(total_steps=8)), FixedScheduleStepCache)
        json.dumps(tel, allow_nan=False)

        # Trigger age_repair with every=3 and max_cache_age=2 (gap of 2 steps forces age repair).
        age_cache = FrequencyStepCache(FSCCacheConfig(total_steps=10, every=4, keep_first_steps=1, keep_last_steps=1, sync_anchor_interval=8, max_cache_age=2))
        for idx in range(5):
            age_cache.step(idx, lambda x: x + 0.5, smooth)
        self.assertGreaterEqual(age_cache.telemetry()["age_repairs"], 1)

    def test_spark_h3_audio_text_ref_dense_exemption(self) -> None:
        segments = [
            (0, 64, "text"),
            (64, 160, "ref_img"),
            (160, 224, "ref_audio"),
            (224, 300, "audio"),
            (300, 1000, "video"),
        ]
        spec = AudioProtectedCacheSpec(enabled=True, rel_l1_thresh=0.15, max_consecutive_skip=2)
        for kind in ("audio", "ref_audio", "cond_audio", "text", "ref_img", "cond"):
            self.assertFalse(spec.allow_reuse_segment(kind, 4, 10, consecutive_skips=0, rel_l1=0.01), kind)
        self.assertTrue(spec.allow_reuse_segment("video", 4, 10, consecutive_skips=0, rel_l1=0.05))

        plan = build_dense_exempt_plan(segments, cache_spec=spec)
        self.assertTrue(plan.all_protected_dense)
        self.assertEqual(plan.audio_exempt_pct, 100.0)
        self.assertEqual(plan.ref_exempt_pct, 100.0)
        self.assertEqual(plan.text_exempt_pct, 100.0)
        mask = build_token_dense_mask(segments, cache_spec=spec)
        self.assertTrue(all(mask[:300]))
        self.assertFalse(any(mask[300:]))
        self.assertTrue(assert_dense_exempt(segments, [300, 500, 999], cache_spec=spec)["ok"])
        with self.assertRaises(ValueError):
            assert_dense_exempt(segments, [250, 400], cache_spec=spec)
        bounds = compute_packed_prefix_exempt_bounds(segments, cache_spec=spec)
        self.assertEqual(bounds["prefix_exempt_end"], 300)
        bundle = build_speed_patch_bundle(enable_vsa_patch=True, enable_feature_cache=True)
        self.assertTrue(validate_sparse_exemption_bundle(bundle, segments)["all_protected_dense"])


class TestLatentPrunerBridge(unittest.TestCase):
    def test_zero_decode_bridge_into_conformal_pruner_and_gate(self) -> None:
        pruner = DualThresholdConformalPruner(tau_accept=0.12, tau_abort=0.45, min_accept_step=1)
        gate = AuditedStoppingGate(audit_rate=0.5, min_audit_samples=5, min_armed_audits=5)
        bridge = LatentPrunerBridge(pruner, gate=gate)

        ref_v = np.ones((4, 8), dtype=np.float32)
        good_res = bridge.evaluate_latent_step(
            candidate_id="cand_good",
            step_k=2,
            max_k=6,
            pred_velocity=ref_v * 1.02,
            ref_velocity=ref_v,
            draft_cdf=np.linspace(0.0, 1.0, 16),
            target_cdf=np.linspace(0.0, 1.0, 16) + 0.01,
        )
        self.assertEqual(good_res["raw_decision"], "accept")
        self.assertTrue(good_res["zero_decode"])
        self.assertFalse(good_res["decode_performed"])
        self.assertTrue(verify_stop_receipt(good_res["receipt"]))

        bad_res = bridge.evaluate_latent_step(
            candidate_id="cand_bad",
            step_k=2,
            max_k=6,
            pred_velocity=ref_v * 3.0,
            ref_velocity=ref_v,
            draft_cdf=np.zeros((16,), dtype=np.float32),
            target_cdf=np.ones((16,), dtype=np.float32),
        )
        self.assertEqual(bad_res["raw_decision"], "abort")
        self.assertEqual(bad_res["effective_action"], "continue")  # SHADOW gate

        nan_res = bridge.evaluate_latent_step(
            candidate_id="cand_nan",
            step_k=2,
            max_k=6,
            pred_velocity=np.array([np.nan, 1.0]),
            ref_velocity=np.array([1.0, 1.0]),
        )
        self.assertTrue(nan_res["fail_closed"])
        self.assertEqual(nan_res["raw_decision"], "abort")
        self.assertEqual(bridge.telemetry()["decode_calls"], 0)
        self.assertAlmostEqual(compute_genrm_velocity_error_delta(ref_v, ref_v), 0.0)
        self.assertGreaterEqual(compute_draft_forcing_cdf_rmse([0.0, 0.1], [1.0, 1.1], already_cdf=False), 0.0)
        json.dumps(bridge.telemetry(), allow_nan=False)


class TestND03AndSplits(unittest.TestCase):
    def test_nd03_offload_failures_surfaced_and_vae_dtype_honored(self) -> None:
        class _BadOffloadMod:
            def to(self, dev: str) -> None:
                raise RuntimeError(f"cannot_move_to_{dev}")

        owner = types.SimpleNamespace(text_encoder=_BadOffloadMod())
        errs: list[dict[str, str]] = []
        with self.assertLogs("koma_h3.runtime.av_diffusion.utils", level="ERROR"):
            ok = _offload_module(owner, "text_encoder", clear_attr=False, errors=errs)
        self.assertFalse(ok)
        self.assertEqual(len(errs), 1)
        with self.assertRaises(RuntimeError):
            _offload_module(owner, "text_encoder", clear_attr=False, errors=errs, raise_on_error=True)

        # _unload_dit_module surfaces .to("cpu") failure cleanly.
        class _BadPipe:
            transformer = _BadOffloadMod()

        dit_errs: list[dict[str, str]] = []
        with self.assertRaises(RuntimeError):
            _unload_dit_module(
                _BadPipe(),
                FixedScheduleStepCache(StepCacheConfig(total_steps=4)),
                {"prompt_embeds": None, "negative_prompt_embeds": None},
                {"group_offload_kwargs": None},
                dit_errs,
            )
        self.assertEqual(len(dit_errs), 1)

        # Full executor surfaces offload_errors + marks stage unloaded_cleanly=False + honors fp16 decode dtype.
        frames = [np.zeros((8, 8, 3), dtype=np.uint8)]

        class _PipeWithBadTE:
            def __init__(self) -> None:
                self.text_encoder = _BadOffloadMod()
                self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(in_channels=48, out_channels=48))
                self.vae = types.SimpleNamespace(
                    config=types.SimpleNamespace(z_dim=48, in_channels=12),
                    dtype="torch.bfloat16",
                    enable_tiling=lambda **kw: None,
                    to=lambda dev: self.vae,
                    decode=lambda lat: types.SimpleNamespace(sample=frames),
                )

            def __call__(self, **kw: object) -> object:
                return types.SimpleNamespace(frames="LAT")

        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            ex = NativeDiffusersAVExecutor(
                decode_dtype="float16",
                _pipeline_factory=lambda **kw: _PipeWithBadTE(),
                _video_writer_fn=lambda f, p, fps=24.0: (p.write_bytes(b"MP4"), len(f))[1],
            )
            with self.assertLogs("koma_h3.runtime.av_diffusion", level="ERROR"):
                rep = ex.execute_diffusion(_stub_ir(steps=2), out_dir=Path(td) / "out", dry_run=False, model_path=gguf)
        self.assertEqual(rep.status, "executed_in_process")
        self.assertGreater(rep.metrics["offload_error_count"], 0)
        self.assertFalse(rep.artifacts["sub_stages"][0]["unloaded_cleanly"])
        self.assertEqual(rep.artifacts["vae_input_dtype"], "float16")
        dec_pd = next(d for d in rep.artifacts["planner_decisions"] if d["stage"] == "stage_2c_vae_decode")
        self.assertEqual(dec_pd["input_dtype"], "float16")
        json.dumps(rep.to_dict(), allow_nan=False)

    def test_split_facades_loc_caps_hygiene_and_lazy_imports(self) -> None:
        self.assertIsNotNone(DEFAULT_BACKEND_REGISTRY.get("wan22_apache"))
        self.assertEqual(len(build_three_stage_plan("k").stages), 3)
        self.assertIsNotNone(VRAMStageGuard())
        self.assertIsNotNone(NativeFilmEngine())

        win_home_re = re.compile(r"[A-Za-z]:\\Users\\")
        posix_home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
        for rel, cap in _LOC_CAPS.items():
            path = REPO_ROOT / rel
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CR in {rel}")
            text = raw.decode("utf-8")
            loc = len(text.splitlines())
            self.assertLessEqual(loc, cap, f"{rel} has {loc} LOC > cap {cap}")
            self.assertNotIn(_VS_TOK, text.lower(), rel)
            self.assertIsNone(win_home_re.search(text), rel)
            self.assertIsNone(posix_home_re.search(text), rel)
            tree = ast.parse(text, filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], _BANNED_TOP_LEVEL, rel)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], _BANNED_TOP_LEVEL, rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    self.fail(f"Silent except:pass found in {rel}:{node.lineno}")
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
                    self.assertTrue(guarded, f"{rel}:{node.lineno} lacks allow_nan=False")

        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.runtime.residency_guard, koma_h3.runtime.attn_policy, "
            "koma_h3.runtime.fsc_step_cache, koma_h3.runtime.sparse_exempt, "
            "koma_h3.harness.latent_pruner_bridge, koma_h3.runtime.step_cache, "
            "koma_h3.runtime.speed_patches, koma_h3.runtime.native_vram_stage, "
            "koma_h3.runtime.memory_orchestrator, koma_h3.runtime.backend_registry, "
            "koma_h3.runtime.native_engine, koma_h3.runtime.native_av_diffusion; "
            f"bad = sorted(m for m in {sorted(_BANNED_TOP_LEVEL)!r} if m in sys.modules); "
            "assert not bad, bad; print('P3A_CLEAN_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("P3A_CLEAN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
