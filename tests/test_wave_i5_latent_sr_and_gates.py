"""Wave I.5 latent-SR, VoxCPM2 backend, letterbox/funnel gates, 3s-kill & poster prepend tests.

Pure CPU + NumPy, zero top-level torch/diffusers/voxcpm/PIL/cv2 imports, zero downloads.
"""

from __future__ import annotations

import ast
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

from koma_h3.critic.optics_audit import audit_hidden_letterbox_bars, compute_still_triage_funnel_stats
from koma_h3.harness.surgical_repair import (
    BoundedRepairExecutor,
    DEFECT_TO_REPAIR_ACTION,
    diagnose_three_second_kill_layer,
)
from koma_h3.runtime.h3 import (
    LatentUpscaleRefineSpec,
    plan_latent_upscale_refine_schedule,
    plan_reference_token_pruning,
)
from koma_h3.runtime.av_diffusion import upsample_video_latent_numpy_or_torch
from koma_h3.runtime.executors.voice_executor import NativeVoiceSynthesisExecutor
from koma_h3.runtime.executors.voice_helpers import discover_local_voxcpm2_model
from koma_h3.satsuei.canonical_upscale import build_lossless_poster_prepend_plan

_BANNED_TOP_LEVEL = frozenset({
    "torch",
    "diffusers",
    "voxcpm",
    "PIL",
    "qwen_tts",
    "soundfile",
    "cv2",
    "transformers",
    "onnxruntime",
})

_WAVE_I5_FILES: tuple[str, ...] = (
    "koma_h3/runtime/executors/__init__.py",
    "koma_h3/runtime/av_diffusion/__init__.py",
    "koma_h3/runtime/h3/__init__.py",
    "koma_h3/satsuei/canonical_upscale.py",
    "koma_h3/critic/gate_runner.py",
    "koma_h3/harness/surgical_repair.py",
    "tests/test_wave_i5_latent_sr_and_gates.py",
)


def _stub_voice_ir() -> types.SimpleNamespace:
    blk = types.SimpleNamespace(
        block_id="blk_01",
        index=0,
        role="hook",
        duration_s=2.0,
        frame_count=48,
        fps=24,
        speaker_id="修表匠",
        emotion="calm",
        dialogue_zh="这只表慢了三秒。",
        ref_audio="",
        acting_route={},
    )
    return types.SimpleNamespace(
        blocks=(blk,),
        color_script=({"color_script": {"palette_name": "brass"}},),
        story_script={"setting": "watch shop", "wish_text": "修表匠修表"},
        bpm=None,
        planned_holds=(),
    )


class TestVoxCPM2PluggableBackend(unittest.TestCase):
    def test_worker_code_compiles_and_auto_fallback(self) -> None:
        worker_src = (REPO_ROOT / "koma_h3" / "_workers" / "voxcpm2_worker.py").read_text(encoding="utf-8")
        tree = ast.parse(worker_src, filename="koma_h3/_workers/voxcpm2_worker.py")
        self.assertTrue(any(isinstance(n, ast.FunctionDef) and n.name == "run_voxcpm2_job" for n in tree.body))
        self.assertIn("load_denoiser=False", worker_src)
        self.assertIn("reference_wav_path", worker_src)
        self.assertIn("MASTER_SAMPLE_RATE_HZ", worker_src)
        self.assertIn("biometric_clones", worker_src)

        # In auto mode with no local VoxCPM2 weights/package, falls back cleanly to qwen3_tts.
        with mock.patch(
            "koma_h3.runtime.executors.voice_executor.discover_local_voxcpm2_model",
            return_value={"repo_id": "openbmb/VoxCPM2", "model_path": None, "weights_found": False, "package_available": False, "ready": False, "local_files_only": True, "source": ""},
        ):
            ex = NativeVoiceSynthesisExecutor(voice_backend="auto")
            rep = ex.execute_voice(_stub_voice_ir(), dry_run=True)
        self.assertEqual(rep.artifacts["voice_plan"]["selected_voice_backend"], "qwen3_tts")

        # Explicit voxcpm2 with missing weights returns honest blocked_dependency.
        with mock.patch(
            "koma_h3.runtime.executors.voice_executor.discover_local_voxcpm2_model",
            return_value={"repo_id": "openbmb/VoxCPM2", "model_path": None, "weights_found": False, "package_available": False, "ready": False, "local_files_only": True, "source": ""},
        ):
            ex_vox = NativeVoiceSynthesisExecutor(voice_backend="voxcpm2")
            rep_vox = ex_vox.execute_voice(_stub_voice_ir(), dry_run=False)
        self.assertEqual(rep_vox.status, "blocked_dependency")
        self.assertEqual(rep_vox.error, "voxcpm2_weights_not_found_locally")
        self.assertEqual(rep_vox.metrics["biometric_clones"], 0)
        json.dumps(rep_vox.to_dict(), allow_nan=False)

        with self.assertRaises(ValueError):
            NativeVoiceSynthesisExecutor(voice_backend="unknown_tts")

    def test_discover_local_voxcpm2_model_skips_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td) / "hub"
            snap = hub / "models--openbmb--VoxCPM2" / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            (snap / "model.safetensors.incomplete").write_bytes(b"PART")
            with (
                mock.patch.dict(os.environ, {"HF_HOME": td, "HF_HUB_CACHE": str(hub)}),
                mock.patch.object(Path, "home", return_value=Path(td)),
                mock.patch("importlib.util.find_spec", return_value=None),
            ):
                miss = discover_local_voxcpm2_model()
            self.assertFalse(miss["weights_found"])
            self.assertFalse(miss["ready"])

            (snap / "config.json").write_text("{}", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"HF_HOME": td, "HF_HUB_CACHE": str(hub)}),
                mock.patch.object(Path, "home", return_value=Path(td)),
                mock.patch("importlib.util.find_spec", return_value=None),
            ):
                hit = discover_local_voxcpm2_model()
            self.assertTrue(hit["weights_found"])
            self.assertFalse(hit["package_available"])
            self.assertFalse(hit["ready"])
            json.dumps(hit, allow_nan=False)


class TestLatentUpscaleAndReferencePruning(unittest.TestCase):
    def test_latent_upscale_schedule_and_numpy_upsample(self) -> None:
        spec = LatentUpscaleRefineSpec(
            base_width=832,
            base_height=480,
            scale_factor=1.5,
            base_steps=8,
            refine_steps=4,
            refine_sigma=0.35,
            alignment_multiple=16,
        )
        self.assertEqual((spec.target_width, spec.target_height), (1248, 720))
        plan = plan_latent_upscale_refine_schedule(spec)
        self.assertFalse(plan["latent_bridge"]["intermediate_vae_roundtrip"])
        self.assertTrue(plan["latent_bridge"]["memory_saved_vs_vae_roundtrip"])
        self.assertEqual(len(plan["stage_b_refine"]["sigmas"]), 5)
        self.assertEqual(plan["stage_b_refine"]["sigmas"][-1], 0.0)
        self.assertLess(plan["estimated_compute_ratio_vs_full_target"], 1.0)
        json.dumps(plan, allow_nan=False)

        with self.assertRaises(ValueError):
            LatentUpscaleRefineSpec(intermediate_vae_roundtrip=True)

        lat5 = np.arange(1 * 4 * 2 * 6 * 8, dtype=np.float32).reshape(1, 4, 2, 6, 8)
        up5 = upsample_video_latent_numpy_or_torch(lat5, scale_factor=1.5, mode="bilinear")
        self.assertEqual(up5.shape, (1, 4, 2, 9, 12))
        self.assertEqual(up5.dtype, np.float32)

        lat4 = lat5[0]
        up4 = upsample_video_latent_numpy_or_torch(lat4, target_hw=(10, 14), mode="nearest")
        self.assertEqual(up4.shape, (4, 2, 10, 14))

    def test_reference_token_pruning_budget(self) -> None:
        res = plan_reference_token_pruning(2000, prune_ratio=0.75, base_video_tokens=4096)
        self.assertTrue(res["in_recommended_band"])
        self.assertTrue(res["reference_resolution_preserved"])
        self.assertEqual(res["kept_ref_tokens"], 500)
        self.assertEqual(res["pruned_ref_tokens"], 1500)
        self.assertGreater(res["estimated_video_attn_speedup"], 1.2)
        self.assertGreater(res["estimated_full_self_attn_speedup"], 1.5)
        json.dumps(res, allow_nan=False)

        with self.assertRaises(ValueError):
            plan_reference_token_pruning(1000, prune_ratio=0.95)


class TestLetterboxFunnelKillLayerAndPoster(unittest.TestCase):
    def test_audit_hidden_letterbox_bars(self) -> None:
        clean = np.full((6, 120, 160, 3), 120, dtype=np.uint8)
        ok = audit_hidden_letterbox_bars(clean)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["top_bar_px"], 0)
        self.assertEqual(ok["bottom_bar_px"], 0)
        self.assertEqual(ok["crop_box"], [0, 0, 160, 120])
        self.assertEqual(ok["active_height_ratio"], 1.0)

        barred = clean.copy()
        barred[:, :16, :, :] = 4
        barred[:, -20:, :, :] = 2
        bad = audit_hidden_letterbox_bars(barred)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["defect_code"], "hidden_letterbox_bars")
        self.assertEqual(bad["top_bar_px"], 16)
        self.assertEqual(bad["bottom_bar_px"], 20)
        self.assertEqual(bad["crop_box"], [0, 16, 160, 100])
        self.assertAlmostEqual(bad["active_height_ratio"], 84 / 120, places=4)
        json.dumps(bad, allow_nan=False)

    def test_still_triage_funnel_stats(self) -> None:
        res = compute_still_triage_funnel_stats(100, 20, 10, 5, still_cost=1.0, video_cost=20.0)
        self.assertEqual(res["stills_per_final_shot"], 20.0)
        self.assertEqual(res["still_triage_rejection_rate"], 0.8)
        self.assertEqual(res["video_roll_hit_rate"], 0.5)
        self.assertGreater(res["cost_savings_ratio"], 5.0)
        json.dumps(res, allow_nan=False)

    def test_diagnose_three_second_kill_layer_preserves_19_repair_keys(self) -> None:
        self.assertEqual(len(DEFECT_TO_REPAIR_ACTION), 21)
        cases = (
            ("prop_deforms", "keyframe", "keyframe_add_prop_turnaround"),
            ("closeup_face_blur", "camera", "lens_50_85mm_slow_camera"),
            ("mid_action_teleport", "script", "script_one_shot_one_intent"),
            ("hidden_letterbox_bars", "compositor", "compositor_center_crop_fullframe"),
        )
        ex = BoundedRepairExecutor()
        for symptom, exp_layer, exp_action in cases:
            r = diagnose_three_second_kill_layer(symptom)
            self.assertTrue(r["matched"])
            self.assertEqual(r["layer"], exp_layer)
            self.assertEqual(r["action"], exp_action)
            self.assertEqual(ex.diagnose_kill_layer(symptom), r)
            json.dumps(r, allow_nan=False)

        unknown = diagnose_three_second_kill_layer("mystery_glitch")
        self.assertFalse(unknown["matched"])
        self.assertEqual(unknown["action"], "human_review_required")

    def test_build_lossless_poster_prepend_plan(self) -> None:
        plan = build_lossless_poster_prepend_plan(
            "poster.png",
            "main.mp4",
            "final.mp4",
            duration_s=0.5,
            width=1920,
            height=1080,
            fps=24.0,
        )
        self.assertFalse(plan["main_film_reencoded"])
        self.assertEqual(plan["poster_frames"], 12)
        self.assertEqual(plan["avcc_alignment"]["sar"], "1:1")
        self.assertIn("setsar=1", " ".join(plan["poster_encode_cmd"]))
        self.assertIn("-c:v", plan["concat_cmd"])
        self.assertEqual(plan["concat_cmd"][plan["concat_cmd"].index("-c:v") + 1], "copy")
        self.assertIn("poster_frame0_aligned.mp4", plan["concat_list_content"])
        self.assertIn("main.mp4", plan["concat_list_content"])
        json.dumps(plan, allow_nan=False)


class TestWaveI5Hygiene(unittest.TestCase):
    def test_utf8_lf_no_banned_imports_and_allow_nan_false(self) -> None:
        for rel in _WAVE_I5_FILES:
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
            "import koma_h3.runtime.executors, koma_h3.runtime.av_diffusion, "
            "koma_h3.runtime.h3, koma_h3.satsuei.canonical_upscale, "
            "koma_h3.critic.gate_runner, koma_h3.harness.surgical_repair; "
            "banned = ('torch', 'diffusers', 'voxcpm', 'PIL', 'qwen_tts', 'soundfile', 'cv2', 'transformers', 'onnxruntime'); "
            "bad = [m for m in banned if m in sys.modules]; "
            "assert not bad, bad; print('WAVE_I5_CLEAN_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("WAVE_I5_CLEAN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
