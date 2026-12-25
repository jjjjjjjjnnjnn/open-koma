"""Zero-external-call isolation and native in-process engine tests (pure CPU)."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.request

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.contracts_types import StoryWriterProtocol
from koma_h3.runtime.native_av_ops import (
    LayerStreamBudgetPlanner,
    MOSAICacheScheduler,
    NativePrefixMaskSchedule,
    SinkFrameRoPEPhaseShift,
)
from koma_h3.runtime.native_engine import NativeFilmEngine
from koma_h3.runtime.native_llm import NativeLocalCreativeWriter, discover_local_gguf_models
from koma_h3.runtime.native_vram_stage import (
    ExternalServiceForbiddenError,
    NativeExecutionPolicy,
    VRAMStageGuard,
)

_NON_RAIN_WISHES: tuple[tuple[str, str], ...] = (
    ("黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画", "folklore_irony_satire"),
    ("傲娇黑猫娘举着麦克风贴脸互动，竖屏治愈", "intimate_pov_micro_acting"),
    ("打工人摸鱼反差五星角色前瞻，快节奏搞笑", "absurd_workplace_inversion"),
)

_BANNED_TOP_LEVEL_ML = frozenset({
    "torch",
    "llama_cpp",
    "transformers",
    "diffusers",
    "comfy_kitchen",
    "spandrel",
})


class TestNativeEngineIsolation(unittest.TestCase):
    def test_zero_external_call_isolation_across_three_wishes(self) -> None:
        engine = NativeFilmEngine()
        with (
            mock.patch.object(
                urllib.request,
                "urlopen",
                side_effect=AssertionError("FORBIDDEN_EXTERNAL_CALL"),
            ) as m_url,
            mock.patch.object(
                socket,
                "create_connection",
                side_effect=AssertionError("FORBIDDEN_EXTERNAL_CALL"),
            ) as m_sock,
        ):
            for wish_text, expected_arch in _NON_RAIN_WISHES:
                out = engine.run_wish_native(wish_text, backend="wan22_apache", apache_only=True, dry_run=True)
                self.assertEqual(out["execution_mode"], "native_in_process")
                self.assertEqual(out["external_daemons_called"], 0)
                self.assertTrue(out["story_critic"]["passed"], out["story_critic"])
                self.assertTrue(out["verified_pass"], out["ir_validation"])
                self.assertEqual(out["director_ir"]["story_script"]["archetype"], expected_arch)
                self.assertEqual(len(out["stages"]), 4)
                self.assertTrue(all(st["unloaded_cleanly"] for st in out["stages"]))
                json.dumps(out, ensure_ascii=False, allow_nan=False)

        self.assertEqual(m_url.call_count, 0)
        self.assertEqual(m_sock.call_count, 0)

    def test_wish_cli_default_native_zero_daemons(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-B",
                str(REPO_ROOT / "scripts" / "wish.py"),
                "--legacy",
                "--wish",
                _NON_RAIN_WISHES[0][0],
                "--backend",
                "wan22_apache",
                "--apache-only",
                "--dry-run",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary.get("execution_mode"), "native_in_process")
        self.assertEqual(summary.get("external_daemons_called"), 0)
        self.assertTrue(summary.get("verified_pass"))

    def test_discover_local_gguf_models_ranks_writer_author_and_unload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_llm_") as tmp:
            llm_dir = Path(tmp) / "models" / "llm"
            llm_dir.mkdir(parents=True, exist_ok=True)
            coder = llm_dir / "qwen2.5-coder-7b-Q4_K_M.gguf"
            writer_gguf = llm_dir / "Qwen3.5-9B-Writer-Author-Q4_K_M.gguf"
            embed = llm_dir / "nomic-embed-text.gguf"
            for fp in (coder, writer_gguf, embed):
                fp.write_bytes(b"GGUF")

            ranked = discover_local_gguf_models(search_dirs=[llm_dir])
            self.assertEqual(len(ranked), 2)
            self.assertEqual(ranked[0].name, "Qwen3.5-9B-Writer-Author-Q4_K_M.gguf")
            self.assertNotIn("nomic-embed-text.gguf", [p.name for p in ranked])

            writer = NativeLocalCreativeWriter(gguf_path=writer_gguf, backend="deterministic")
            self.assertIsInstance(writer, StoryWriterProtocol)
            self.assertEqual(writer.writer_kind, "native_deterministic_fallback")

            # Simulate a live in-process handle and verify unload clears it cleanly.
            writer._handle = object()
            writer._tokenizer = object()
            writer._active_backend = "llama_cpp"
            unload_res = writer.unload()
            self.assertTrue(unload_res["unloaded"])
            self.assertTrue(unload_res["had_handle"])
            self.assertIsNone(writer._handle)
            self.assertIsNone(writer._tokenizer)
            self.assertEqual(writer.writer_kind, "native_deterministic_fallback")

    def test_native_policy_blocks_external_and_local_daemon_urls(self) -> None:
        policy = NativeExecutionPolicy()
        forbidden_urls = (
            "http://127.0.0.1:8188",
            "http://127.0.0.1:11434",
            "http://127.0.0.1:1234",
            "https://api.openai.com",
            "ws://127.0.0.1:8188/ws",
        )
        for bad_url in forbidden_urls:
            with self.assertRaises(ExternalServiceForbiddenError, msg=bad_url):
                policy.assert_no_external_url(bad_url)
        # Pure local filesystem paths must remain allowed.
        policy.assert_no_external_url("models/llm/Qwen3.5-9B-Writer-Author-Q4_K_M.gguf")

    def test_vram_stage_guard_blocks_nesting_and_always_unloads(self) -> None:
        guard = VRAMStageGuard()
        unload_calls: list[str] = []

        # Nested stage entry must raise RuntimeError while outer unload still fires.
        with self.assertRaises(RuntimeError):
            with guard.stage("outer", "native_llm", unload_fn=lambda: unload_calls.append("outer")):
                self.assertEqual(guard.active_stage, "outer")
                with guard.stage("inner", "native_av"):
                    pass
        self.assertEqual(unload_calls, ["outer"])
        self.assertIsNone(guard.active_stage)
        self.assertEqual(len(guard.records), 1)
        self.assertTrue(guard.records[0].unloaded_cleanly)

        # Exception inside run_stage must still execute unload_fn.
        def _boom() -> None:
            raise ValueError("stage_failure")

        with self.assertRaises(ValueError):
            guard.run_stage("failing", "native_keyframe", _boom, unload_fn=lambda: unload_calls.append("failing"))
        self.assertEqual(unload_calls, ["outer", "failing"])
        self.assertIsNone(guard.active_stage)
        self.assertEqual(len(guard.records), 2)
        self.assertTrue(guard.records[1].unloaded_cleanly)

    def test_native_frontier_ops_math(self) -> None:
        # 1. SinkFrameRoPEPhaseShift across blocks 0, 1, 2
        r0 = SinkFrameRoPEPhaseShift.compute_block_phase_offsets(0, 124, 39)
        r1 = SinkFrameRoPEPhaseShift.compute_block_phase_offsets(1, 124, 39)
        r2 = SinkFrameRoPEPhaseShift.compute_block_phase_offsets(2, 124, 39)
        self.assertEqual(r0["raw_phase_offsets_rad"][0], 0.0)
        self.assertNotEqual(r1["raw_phase_offsets_rad"][0], 0.0)
        self.assertNotEqual(r2["raw_phase_offsets_rad"][0], r1["raw_phase_offsets_rad"][0])
        self.assertEqual(r1, SinkFrameRoPEPhaseShift.compute_block_phase_offsets(1, 124, 39))
        for rec in (r0, r1, r2):
            self.assertTrue(all(math.isfinite(x) for x in rec["phase_offsets_rad"]))
            self.assertTrue(all(math.isfinite(x) for x in rec["raw_phase_offsets_rad"]))

        # 2. NativePrefixMaskSchedule(124, 39)
        mask = NativePrefixMaskSchedule.build_prefix_mask(124, 39)
        weights = mask["weights"]
        self.assertEqual(len(weights), 124)
        self.assertEqual(mask["audio_context_ticks"], 65)
        self.assertAlmostEqual(mask["dit_feature_guard"], 0.55, places=4)
        self.assertAlmostEqual(mask["ref_lighting_balance"], 1.6, places=4)
        self.assertTrue(all(0.0 <= w <= 1.0 for w in weights))
        self.assertTrue(all(weights[i] >= weights[i + 1] for i in range(len(weights) - 1)))
        self.assertEqual(weights[0], 1.0)
        self.assertEqual(weights[-1], 0.0)

        # 3. LayerStreamBudgetPlanner across 8/16/24 GB tiers
        p8 = LayerStreamBudgetPlanner.plan_layer_streaming(vram_budget_mib=7400)
        self.assertTrue(p8["fits_budget"])
        self.assertLessEqual(p8["peak_vram_est_mib"], 7400.0)
        self.assertTrue(p8["streaming_required"])
        self.assertGreater(p8["mmap_streamed_blocks"], 0)

        for high_mib in (16384, 24576):
            ph = LayerStreamBudgetPlanner.plan_layer_streaming(vram_budget_mib=high_mib)
            self.assertEqual(ph["resident_blocks"], 50)
            self.assertEqual(ph["mmap_streamed_blocks"], 0)
            self.assertFalse(ph["streaming_required"])

        # 4. MOSAICacheScheduler
        s_on = MOSAICacheScheduler.compute_cache_schedule(steps=8, flat_cel_hint=0.80, max_consecutive_skip=1)
        self.assertEqual(s_on["schedule"][0], "compute")
        self.assertEqual(s_on["schedule"][-1], "compute")
        self.assertGreater(s_on["reused_steps"], 0)
        run = 0
        for act in s_on["schedule"]:
            run = run + 1 if act == "reuse_cache" else 0
            self.assertLessEqual(run, 1)

        s_two = MOSAICacheScheduler.compute_cache_schedule(steps=8, flat_cel_hint=0.85, max_consecutive_skip=2)
        run = 0
        for act in s_two["schedule"]:
            run = run + 1 if act == "reuse_cache" else 0
            self.assertLessEqual(run, 2)

        s_off = MOSAICacheScheduler.compute_cache_schedule(steps=8, flat_cel_hint=0.50, max_consecutive_skip=2)
        self.assertEqual(s_off["reused_steps"], 0)
        self.assertTrue(all(a == "compute" for a in s_off["schedule"]))

    def test_native_modules_hygiene_and_zero_banned_ml_imports(self) -> None:
        win_home_re = re.compile(r"[A-Za-z]:\\Users\\")
        posix_home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
        email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        paths = (
            REPO_ROOT / "koma_h3" / "runtime" / "native_vram_stage.py",
            REPO_ROOT / "koma_h3" / "runtime" / "native_llm.py",
            REPO_ROOT / "koma_h3" / "runtime" / "native_av_ops.py",
            REPO_ROOT / "koma_h3" / "runtime" / "native_engine.py",
            Path(__file__).resolve(),
        )
        for path in paths:
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {path.name}")
            self.assertNotIn(b"\r", raw, f"CR in {path.name}")
            text = raw.decode("utf-8")
            self.assertIsNone(win_home_re.search(text), f"Windows home path in {path.name}")
            self.assertIsNone(posix_home_re.search(text), f"POSIX home path in {path.name}")
            self.assertIsNone(email_re.search(text), f"Email in {path.name}")
            tree = ast.parse(text, filename=path.name)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, _BANNED_TOP_LEVEL_ML, f"Banned import {top} in {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".")[0]
                    self.assertNotIn(top, _BANNED_TOP_LEVEL_ML, f"Banned from-import {top} in {path.name}")


if __name__ == "__main__":
    unittest.main()
