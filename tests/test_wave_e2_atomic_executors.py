"""Wave E2 atomic stage executor, layer decoupling, and motion density tests (pure CPU)."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.contracts_types import (
    AVDiffusionExecutorProtocol,
    DefectTrace,
    KeyframeExecutorProtocol,
    OPTICS_DEFECT_CODES,
    StageExecutionReport,
    VALID_DEFECT_CODES,
    VideoFinishExecutorProtocol,
    VoiceSynthesisExecutorProtocol,
    summarize_stage_render_status,
)
from koma_h3.harness.surgical_repair import (
    DEFECT_TO_REPAIR_ACTION,
    DefectTrace as ReexportedDefectTrace,
)
from koma_h3.runtime.native_engine import NativeFilmEngine
from koma_h3.runtime.executors.keyframe_executor import PlanOnlyKeyframeExecutor
from koma_h3.runtime.executors.upscale_executor import NativeVideoFinishExecutor
from koma_h3.runtime.executors.video_executor import PlanOnlyAVDiffusionExecutor
from koma_h3.runtime.executors.voice_executor import NativeVoiceSynthesisExecutor
from koma_h3.runtime.native_llm import NativeLocalCreativeWriter
from koma_h3.runtime.native_vram_stage import ExternalServiceForbiddenError
from koma_h3.wish_brain._acting_grammar_ops import plan_motion_density_budget
from koma_h3.wish_brain._concept_engine import generate_divergent_concepts
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.memory.world_ledger import WorldStateLedger


def _make_sample_ir(wish: str = "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画"):
    spec = parse_wish(wish, resolution="4k", backend="wan22_apache", apache_only=True)
    ledger = WorldStateLedger()
    anchors = ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
    div = generate_divergent_concepts(spec, k=5)
    return compile_director_ir(
        spec,
        div.winner,
        cast_anchors=anchors,
        strict_anti_ai=True,
        world_ledger=ledger,
        offline_story=True,
    )


class _MockKeyframeExec:
    def execute_keyframe(self, ir, *, out_dir=None, dry_run=True):
        return StageExecutionReport(
            stage_id="stage_1_keyframe",
            status="executed_in_process",
            backend_id="mock_kf",
            artifacts={"keyframe_plan": {"mock": True}},
        )


class _MockDiffusionExec:
    def execute_diffusion(self, ir, *, keyframe_report=None, out_dir=None, dry_run=True):
        return StageExecutionReport(
            stage_id="stage_2_av_diffusion",
            status="executed_in_process",
            backend_id="mock_dit",
            artifacts={"output_mp4": "/tmp/mock_dit.mp4"},
        )


class _MockVoiceExec:
    def execute_voice(self, ir, *, out_dir=None, dry_run=True):
        return StageExecutionReport(
            stage_id="stage_3_voice",
            status="executed_local_subprocess",
            backend_id="mock_tts",
            artifacts={"voice_plan": {"mock": True}},
        )


class _MockFinishExec:
    def execute_finish(self, ir, *, input_video=None, voice_report=None, out_dir=None, dry_run=True):
        return StageExecutionReport(
            stage_id="stage_3_finish",
            status="executed_in_process",
            backend_id="mock_4k",
            artifacts={"output_mp4": "/tmp/mock_4k.mp4"},
        )


class TestWaveE2AtomicExecutors(unittest.TestCase):
    def test_stage_report_validation_and_summary(self) -> None:
        with self.assertRaises(ValueError):
            StageExecutionReport(stage_id="s1", status="bogus", backend_id="b")
        with self.assertRaises(ValueError):
            StageExecutionReport(
                stage_id="s1",
                status="plan_only",
                backend_id="b",
                metrics={"bad": float("nan")},
            )

        r_plan = [
            StageExecutionReport("stage_1_keyframe", "plan_only", "p1"),
            StageExecutionReport("stage_2_av_diffusion", "plan_only", "p2"),
            StageExecutionReport("stage_3_voice", "plan_only", "p3"),
            StageExecutionReport("stage_3_finish", "plan_only", "p4"),
        ]
        self.assertEqual(summarize_stage_render_status(r_plan), ("plan_only", False))

        r_partial = [
            StageExecutionReport("stage_1_keyframe", "plan_only", "p1"),
            StageExecutionReport("stage_2_av_diffusion", "plan_only", "p2"),
            StageExecutionReport("stage_3_voice", "executed_local_subprocess", "tts"),
            StageExecutionReport(
                "stage_3_finish",
                "executed_local_subprocess",
                "cugan",
                artifacts={"output_mp4": "x.mp4"},
            ),
        ]
        self.assertEqual(summarize_stage_render_status(r_partial), ("partial_executed", False))

        r_full_no_mp4 = [
            StageExecutionReport("stage_1_keyframe", "executed_in_process", "kf"),
            StageExecutionReport("stage_2_av_diffusion", "executed_in_process", "dit"),
            StageExecutionReport("stage_3_voice", "executed_in_process", "tts"),
            StageExecutionReport("stage_3_finish", "executed_in_process", "cugan"),
        ]
        self.assertEqual(summarize_stage_render_status(r_full_no_mp4), ("partial_executed", False))

        r_full = [
            StageExecutionReport("stage_1_keyframe", "executed_in_process", "kf"),
            StageExecutionReport("stage_2_av_diffusion", "executed_in_process", "dit"),
            StageExecutionReport("stage_3_voice", "executed_in_process", "tts"),
            StageExecutionReport(
                "stage_3_finish",
                "executed_in_process",
                "cugan",
                artifacts={"output_mp4": "final.mp4"},
            ),
        ]
        self.assertEqual(summarize_stage_render_status(r_full), ("rendered_full", True))

    def test_defect_trace_moved_to_l0_and_critic_decoupled(self) -> None:
        self.assertIs(DefectTrace, ReexportedDefectTrace)
        self.assertEqual(set(DEFECT_TO_REPAIR_ACTION.keys()), set(VALID_DEFECT_CODES))
        self.assertTrue(all(DEFECT_TO_REPAIR_ACTION[c] == "rerender_camera_rig" for c in OPTICS_DEFECT_CODES))
        self.assertTrue(set(OPTICS_DEFECT_CODES) <= set(VALID_DEFECT_CODES))

        critic_path = REPO_ROOT / "koma_h3" / "critic" / "gate_runner.py"
        tree = ast.parse(critic_path.read_text(encoding="utf-8"), filename=str(critic_path))
        harness_imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("koma_h3.harness"):
                harness_imports.append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("koma_h3.harness"):
                        harness_imports.append(alias.name)
        self.assertEqual(harness_imports, [], f"Upward critic->harness imports remain: {harness_imports}")

    def test_protocols_and_native_engine_di(self) -> None:
        self.assertIsInstance(PlanOnlyKeyframeExecutor(), KeyframeExecutorProtocol)
        self.assertIsInstance(PlanOnlyAVDiffusionExecutor(), AVDiffusionExecutorProtocol)
        self.assertIsInstance(NativeVoiceSynthesisExecutor(), VoiceSynthesisExecutorProtocol)
        self.assertIsInstance(NativeVideoFinishExecutor(), VideoFinishExecutorProtocol)

        # Default planner-only mode
        out_plan = NativeFilmEngine().run_wish_native(
            "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
            backend="wan22_apache",
            apache_only=True,
            dry_run=True,
        )
        self.assertEqual(out_plan["render_status"], "plan_only")
        self.assertFalse(out_plan["pixels_rendered"])
        self.assertFalse(out_plan["in_process_dit_available"])
        self.assertIn("stage_reports", out_plan)
        self.assertEqual(set(out_plan["stage_reports"].keys()), {
            "stage_0_creative_brain",
            "stage_1_keyframe",
            "stage_2_av_diffusion",
            "stage_3_voice",
            "stage_3_finish",
        })
        self.assertEqual(len(out_plan["stages"]), 4)
        json.dumps(out_plan, ensure_ascii=False, allow_nan=False)

        # Partial executed (Stage 3 executed, Stage 2 still plan_only)
        eng_partial = NativeFilmEngine(
            voice_executor=_MockVoiceExec(),
            finish_executor=_MockFinishExec(),
        )
        out_part = eng_partial.run_wish_native(
            "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
            backend="wan22_apache",
            apache_only=True,
            dry_run=False,
        )
        self.assertEqual(out_part["render_status"], "partial_executed")
        self.assertFalse(out_part["pixels_rendered"])
        self.assertFalse(out_part["in_process_dit_available"])
        self.assertTrue(all(s["unloaded_cleanly"] for s in out_part["stages"]))

        # Full executed via Protocol DI
        eng_full = NativeFilmEngine(
            keyframe_executor=_MockKeyframeExec(),
            diffusion_executor=_MockDiffusionExec(),
            voice_executor=_MockVoiceExec(),
            finish_executor=_MockFinishExec(),
        )
        out_full = eng_full.run_wish_native(
            "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
            backend="wan22_apache",
            apache_only=True,
            dry_run=False,
        )
        self.assertEqual(out_full["render_status"], "rendered_full")
        self.assertTrue(out_full["pixels_rendered"])
        self.assertTrue(out_full["in_process_dit_available"])
        self.assertTrue(all(s["unloaded_cleanly"] for s in out_full["stages"]))

    def test_voice_and_finish_executor_guards(self) -> None:
        with self.assertRaises(ExternalServiceForbiddenError):
            NativeVoiceSynthesisExecutor(tts_python_exe="http://127.0.0.1:8188/tts")
        with self.assertRaises(ExternalServiceForbiddenError):
            NativeVideoFinishExecutor(upscale_python_exe="http://localhost:11434/upscale")

        ir = _make_sample_ir()
        # Dry run stays plan_only
        v_dry = NativeVoiceSynthesisExecutor().execute_voice(ir, dry_run=True)
        self.assertEqual(v_dry.status, "plan_only")
        f_dry = NativeVideoFinishExecutor().execute_finish(ir, dry_run=True)
        self.assertEqual(f_dry.status, "plan_only")

        # Biometric clone ban
        bad_blk = ir.blocks[0]
        fake_route = {**bad_blk.acting_route, "voice_anchor_tag": "cloned_real_person"}
        bad_obj = type("FakeIR", (), {"blocks": [type("FakeBlk", (), {"block_id": "b1", "speaker_id": "s1", "ref_audio": "", "acting_route": fake_route, "dialogue_zh": "hi"})()]})()
        with self.assertRaises(ValueError):
            NativeVoiceSynthesisExecutor().execute_voice(bad_obj, dry_run=True)

        # Missing runtime in CPU-only env honestly reports blocked_dependency
        with tempfile.TemporaryDirectory(prefix="koma_e2_") as td:
            v_live = NativeVoiceSynthesisExecutor().execute_voice(ir, out_dir=Path(td), dry_run=False)
            self.assertEqual(v_live.status, "blocked_dependency")
            dummy_vid = Path(td) / "clip.mp4"
            dummy_vid.write_bytes(b"fake")
            dummy_model = Path(td) / "model.safetensors"
            dummy_model.write_bytes(b"fake")
            f_live = NativeVideoFinishExecutor(upscale_model_path=dummy_model).execute_finish(
                ir,
                input_video=dummy_vid,
                out_dir=Path(td),
                dry_run=False,
            )
            self.assertEqual(f_live.status, "blocked_dependency")

    def test_native_llm_ctransformers_and_stage_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_ct_") as td:
            fake_gguf = Path(td) / "fake.gguf"
            fake_gguf.write_bytes(b"NOT_REAL")
            writer = NativeLocalCreativeWriter(gguf_path=fake_gguf, backend="ctransformers")
            prose = writer.draft_creative_treatment("黄鼠狼讨封成财神")
            self.assertTrue(prose.strip())
            self.assertIn("ctransformers:", writer.last_load_error)
            rep = writer.stage_report()
            self.assertEqual(rep.stage_id, "stage_0_creative_brain")
            self.assertEqual(rep.status, "plan_only")
            self.assertEqual(rep.backend_id, "native_deterministic_fallback")
            self.assertIn("ctransformers:", rep.error)

    def test_motion_density_budget_and_ir_export(self) -> None:
        static_res = plan_motion_density_budget(
            "locked-off static tripod shot",
            "character stands still by woodblock eaves",
            (),
            duration_s=5.0,
        )
        self.assertTrue(static_res["static_camera_detected"])
        self.assertTrue(static_res["needs_kinetic_micro_beats"])
        self.assertGreaterEqual(len(static_res["injected_micro_beats"]), 3)

        kb_res = plan_motion_density_budget("Ken Burns slow zoom on still", "stands", ())
        self.assertTrue(kb_res["ken_burns_spoof_rejected"])
        self.assertTrue(kb_res["needs_kinetic_micro_beats"])

        dyn_res = plan_motion_density_budget(
            "smooth tracking pan parallax",
            "weasel turns, bows, steps forward as sleeve and lantern swing",
            ("hair", "lantern", "flame", "crowd", "wind"),
            duration_s=5.0,
        )
        self.assertFalse(dyn_res["static_camera_detected"])
        self.assertFalse(dyn_res["needs_kinetic_micro_beats"])
        self.assertEqual(dyn_res["injected_micro_beats"], [])

        ir = _make_sample_ir()
        d = ir.to_dict()
        self.assertIn("motion_density_plan", d)
        self.assertEqual(len(d["motion_density_plan"]), len(ir.blocks))
        json.dumps(d, ensure_ascii=False, allow_nan=False)

    def test_depth_parallax_wcag_contrast_and_eval_flywheel(self) -> None:
        import numpy as np

        from koma_h3.contracts_types import DepthPlaneParallaxSpec
        from koma_h3.critic import cluster_defect_traces, compute_autorater_agreement
        from koma_h3.runtime._fx_packaging_contrast import (
            audit_overlay_pixel_contrast,
            wcag_contrast_ratio,
            wcag_relative_luminance,
        )
        from koma_h3.wish_brain._shot_director_optics import plan_depth_parallax_spec

        # 1. DepthPlaneParallaxSpec contract + ShotDirector integration
        with self.assertRaises(ValueError):
            DepthPlaneParallaxSpec(z_far_speed=2.0, z_mid_speed=1.5, z_near_speed=2.4)
        with self.assertRaises(ValueError):
            DepthPlaneParallaxSpec(depth_mechanism="bogus")
        spec_open = plan_depth_parallax_spec("WS", "tracking-shot", is_opening=True)
        self.assertEqual(spec_open.depth_mechanism, "window_aperture")
        self.assertTrue(spec_open.z_sandwiched_title_allowed)
        self.assertLess(spec_open.z_far_speed, spec_open.z_mid_speed)
        self.assertLess(spec_open.z_mid_speed, spec_open.z_near_speed)
        spec_mid = plan_depth_parallax_spec("MS", "locked-off-shot", is_opening=False)
        self.assertEqual(spec_mid.depth_mechanism, "midground_separation")
        self.assertFalse(spec_mid.z_sandwiched_title_allowed)
        ir = _make_sample_ir()
        self.assertIn("depth_parallax", ir.color_script[0])

        # 2. Pure-NumPy WCAG 2.1 contrast audit
        self.assertAlmostEqual(wcag_relative_luminance((0, 0, 0)), 0.0, places=5)
        self.assertAlmostEqual(wcag_relative_luminance((255, 255, 255)), 1.0, places=5)
        self.assertAlmostEqual(wcag_contrast_ratio((0, 0, 0), (255, 255, 255)), 21.0, places=3)
        dark_frame = np.full((64, 64, 3), 16, dtype=np.uint8)
        ok_res = audit_overlay_pixel_contrast(
            dark_frame,
            [{"item_id": "sub_ok", "bbox_norm": [0.1, 0.7, 0.9, 0.9], "fg_rgb": (255, 255, 255)}],
        )
        self.assertTrue(ok_res["valid"])
        light_frame = np.full((64, 64, 3), 245, dtype=np.uint8)
        bad_res = audit_overlay_pixel_contrast(
            light_frame,
            [{"item_id": "sub_bad", "bbox_norm": [0.1, 0.7, 0.9, 0.9], "fg_rgb": (255, 255, 255)}],
        )
        self.assertFalse(bad_res["valid"])
        self.assertEqual(bad_res["violations"][0]["code"], "contrast_below_wcag_threshold")

        # 3. Eval flywheel defect clustering & autorater Cohen's kappa
        traces = [
            DefectTrace("dead_freeze_motion", "G2", "freeze", "critical", "frozen_ratio", 0.95, 0.9, "frozen", "b1"),
            DefectTrace("dead_freeze_motion", "G2", "freeze", "high", "frozen_ratio", 0.92, 0.9, "frozen", "b2"),
            DefectTrace("axis_180_flip", "G6", "axis", "high", "side", "flip", "lock", "axis flip", "b2"),
        ]
        cl = cluster_defect_traces(traces)
        self.assertEqual(cl["total_traces"], 3)
        self.assertEqual(cl["cluster_count"], 2)
        self.assertEqual(cl["clusters"][0]["defect_code"], "dead_freeze_motion")
        self.assertEqual(cl["clusters"][0]["count"], 2)
        self.assertEqual(cl["clusters"][0]["worst_severity"], "critical")

        agree_perf = compute_autorater_agreement([True, False, True, False], [True, False, True, False])
        self.assertAlmostEqual(agree_perf["cohen_kappa"], 1.0, places=4)
        self.assertEqual(agree_perf["false_reject_rate"], 0.0)
        agree_part = compute_autorater_agreement([True, True, False, False], [True, False, False, False])
        self.assertAlmostEqual(agree_part["cohen_kappa"], 0.5, places=4)
        self.assertAlmostEqual(agree_part["false_reject_rate"], 0.5, places=4)
        # Degenerate all-True edge case stays NaN-free
        agree_deg = compute_autorater_agreement([True, True], [True, True])
        self.assertAlmostEqual(agree_deg["cohen_kappa"], 1.0, places=4)
        json.dumps(agree_deg, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
