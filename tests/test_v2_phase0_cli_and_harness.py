"""Phase 0 verification suite for CLI, core paths, harness, and backend registry (Apache-2.0)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.contracts_types import OPTICS_DEFECT_CODES, VALID_DEFECT_CODES
from koma_h3.core.paths import find_ffmpeg, probe_cuda_runtime, resolve_studio_root
from koma_h3.harness.anytime_director import AnytimeDirector, SurgicalRepairAdapter
from koma_h3.harness.conformal_seed_pruner import AuditedStoppingGate, clopper_pearson_ucb
from koma_h3.harness.surgical_repair import DEFECT_TO_REPAIR_ACTION, route_defect
from koma_h3.runtime import backend_registry
from koma_h3.runtime.backend_registry import (
    DEFAULT_BACKEND_REGISTRY,
    VALID_BACKEND_STATUSES,
    build_backend_workflow,
    select_backend,
)
from koma_h3.runtime.memory_orchestrator import render_wish_block

_OWNED_MODULES: tuple[str, ...] = (
    "koma_h3/core/__init__.py",
    "koma_h3/core/paths.py",
    "koma_h3/cli.py",
    "koma_h3/harness/anytime_director.py",
    "koma_h3/harness/surgical_repair.py",
    "koma_h3/harness/flywheel_exporter.py",
    "koma_h3/harness/conformal_seed_pruner.py",
    "koma_h3/runtime/memory_orchestrator.py",
    "koma_h3/runtime/backend_registry.py",
    "tests/test_v2_phase0_cli_and_harness.py",
)


def _clean_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON token rejected: {token}")


class TestCorePathsAndHygiene(unittest.TestCase):
    def test_paths_env_resolution_ffmpeg_and_cuda_probe(self) -> None:
        self.assertEqual(resolve_studio_root(), REPO_ROOT.resolve())
        with tempfile.TemporaryDirectory(prefix="koma_paths_") as tmp:
            tdir = Path(tmp)
            fake_ff = tdir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
            fake_ff.write_bytes(b"bin")
            with mock.patch.dict(os.environ, {"OPEN_KOMA_STUDIO_ROOT": str(tdir)}):
                self.assertEqual(resolve_studio_root(), tdir.resolve())
            with mock.patch.dict(os.environ, {"OPEN_KOMA_STUDIO_ROOT": "", "KOMA_STUDIO_ROOT": str(tdir)}):
                self.assertEqual(resolve_studio_root(), tdir.resolve())
            self.assertEqual(resolve_studio_root(tdir), tdir.resolve())
            with mock.patch.dict(os.environ, {"OPEN_KOMA_FFMPEG": str(fake_ff)}):
                self.assertEqual(find_ffmpeg(), fake_ff)
            with mock.patch.dict(os.environ, {"OPEN_KOMA_FFMPEG": "", "FFMPEG_BIN": ""}):
                with mock.patch("shutil.which", return_value=None):
                    self.assertEqual(find_ffmpeg(extra_dirs=(tdir,)), fake_ff)

        gpu = probe_cuda_runtime()
        self.assertFalse(gpu["torch_cuda_called"])
        self.assertTrue(gpu["cuda_visible_devices_disabled"])
        self.assertIn("cuda_driver_lib_found", gpu)
        json.dumps(gpu, allow_nan=False)

    def test_subprocess_lazy_imports_and_file_hygiene(self) -> None:
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.core.paths; "
            "import koma_h3.cli; "
            "import koma_h3.harness.anytime_director; "
            "import koma_h3.harness.surgical_repair; "
            "import koma_h3.harness.flywheel_exporter; "
            "import koma_h3.harness.conformal_seed_pruner; "
            "import koma_h3.runtime.memory_orchestrator; "
            "import koma_h3.runtime.backend_registry; "
            "banned = ('torch', 'scipy', 'cv2', 'PIL', 'onnxruntime', 'diffusers', 'transformers'); "
            "leaked = [m for m in banned if m in sys.modules]; "
            "assert not leaked, f'leaked={leaked}'; "
            "print('LAZY_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("LAZY_OK", proc.stdout)

        banned_studio = "video" + "_" + "studio"
        banned_win = "C:" + "\\" + "Users" + "\\"
        banned_file_uri = "file" + ":///"
        posix_home_re = re.compile("/" + "home" + r"/[A-Za-z0-9._-]+/")
        for rel in _OWNED_MODULES:
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CR in {rel}")
            txt = raw.decode("utf-8")
            self.assertNotIn(banned_studio, txt, f"Forbidden workspace literal in {rel}")
            self.assertNotIn(banned_win, txt, f"Windows user path in {rel}")
            self.assertNotIn(banned_file_uri, txt, f"file URI in {rel}")
            self.assertIsNone(posix_home_re.search(txt), f"POSIX home path in {rel}")
            if rel == "koma_h3/core/paths.py":
                self.assertLessEqual(len(txt.splitlines()), 140)


class TestVB01NativeRoutingAndPlanOnly(unittest.TestCase):
    def test_live_native_routes_through_enabled_native_film_engine_success(self) -> None:
        captured: dict[str, object] = {}

        class _FakeEngine:
            def __init__(self, *, enable_native_keyframe: bool = False, enable_native_diffusion: bool = False) -> None:
                captured["enable_native_keyframe"] = enable_native_keyframe
                captured["enable_native_diffusion"] = enable_native_diffusion

            def run_wish_native(self, wish_text: str, **kwargs: object) -> dict[str, object]:
                captured["wish_text"] = wish_text
                captured["kwargs"] = dict(kwargs)
                return {
                    "render_status": "rendered_full",
                    "pixels_rendered": True,
                    "in_process_dit_available": True,
                    "verified_pass": True,
                    "stage_reports": {
                        "stage_1_keyframe": {"status": "executed_in_process", "error": ""},
                        "stage_2_av_diffusion": {"status": "executed_in_process", "error": ""},
                    },
                    "risk_segment_first_idx": 0,
                    "packaging_audit": {"valid": True},
                }

        with mock.patch("koma_h3.harness.anytime_director.NativeFilmEngine", _FakeEngine):
            res = AnytimeDirector(studio_root=REPO_ROOT).direct(
                "Create a 20s cel-shaded rooftop mystery short",
                backend="wan22_apache",
                apache_only=True,
                dry_run=False,
                execution_mode="native",
            )
        self.assertTrue(captured["enable_native_keyframe"])
        self.assertTrue(captured["enable_native_diffusion"])
        self.assertEqual(captured["kwargs"]["dry_run"], False)  # type: ignore[index]
        self.assertTrue(res.verified_pass)
        self.assertEqual(res.native_engine_plan["render_status"], "rendered_full")
        self.assertTrue(res.native_engine_plan["pixels_rendered"])
        self.assertTrue(res.native_engine_plan["native_engine_routed"])
        self.assertEqual(res.block_traces[0].final_status, "passed")

    def test_live_native_reports_blocked_dependency_honestly(self) -> None:
        class _BlockedEngine:
            def __init__(self, *, enable_native_keyframe: bool = False, enable_native_diffusion: bool = False) -> None:
                self.kf = enable_native_keyframe
                self.diff = enable_native_diffusion

            def run_wish_native(self, wish_text: str, **kwargs: object) -> dict[str, object]:
                del wish_text, kwargs
                return {
                    "render_status": "blocked_dependency",
                    "pixels_rendered": False,
                    "in_process_dit_available": False,
                    "verified_pass": True,  # Even if engine IR passed, director must fail closed!
                    "stage_reports": {
                        "stage_1_keyframe": {"status": "blocked_dependency", "error": "missing_dependency: diffusers"},
                        "stage_2_av_diffusion": {"status": "blocked_dependency", "error": "no_local_video_model_found"},
                    },
                }

        with mock.patch("koma_h3.harness.anytime_director.NativeFilmEngine", _BlockedEngine):
            res = AnytimeDirector(studio_root=REPO_ROOT).direct(
                "Create a 20s cel-shaded rooftop mystery short",
                backend="wan22_apache",
                apache_only=True,
                dry_run=False,
                execution_mode="native",
            )
        self.assertFalse(res.verified_pass)
        self.assertEqual(res.native_engine_plan["render_status"], "blocked_dependency")
        self.assertFalse(res.native_engine_plan["pixels_rendered"])
        deps = res.native_engine_plan["missing_dependencies"]
        self.assertIn("stage_1_keyframe: missing_dependency: diffusers", deps)
        self.assertIn("stage_2_av_diffusion: no_local_video_model_found", deps)
        self.assertEqual(res.block_traces[0].final_status, "failed")

    def test_live_native_planned_stub_backend_blocked_without_fake_run(self) -> None:
        res = AnytimeDirector(studio_root=REPO_ROOT).direct(
            "Create a 20s cel-shaded rooftop mystery short",
            backend="ltx_2_5",
            dry_run=False,
            execution_mode="native",
        )
        self.assertFalse(res.verified_pass)
        self.assertEqual(res.native_engine_plan["render_status"], "blocked_dependency")
        self.assertIn("backend_planned_stub:ltx_2_5", res.native_engine_plan["missing_dependencies"])

    def test_cli_plan_only_and_doctor_stay_torch_free(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_cli_p0_") as tmp:
            p_doc = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", "-m", "koma_h3.cli", "doctor", "--json"],
                cwd=str(REPO_ROOT),
                env=_clean_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_doc.returncode, 0, msg=p_doc.stderr or p_doc.stdout)
            doc = json.loads(p_doc.stdout, parse_constant=_reject_nonfinite)
            self.assertFalse(doc["torch_loaded"])

            p_plan = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    "-m",
                    "koma_h3.cli",
                    "--wish",
                    "Create a 20s cel-shaded rooftop mystery short",
                    "--backend",
                    "wan22_apache",
                    "--apache-only",
                    "--execution-mode",
                    "plan-only",
                    "--out-dir",
                    tmp,
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=_clean_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_plan.returncode, 0, msg=p_plan.stderr or p_plan.stdout)
            summary = json.loads(p_plan.stdout, parse_constant=_reject_nonfinite)
            self.assertEqual(summary["execution_mode"], "plan_only")
            self.assertEqual(summary["render_status"], "plan_only")
            self.assertFalse(summary["pixels_rendered"])
            self.assertTrue(summary["verified_pass"])

            p_live = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    "-m",
                    "koma_h3.cli",
                    "--wish",
                    "Create a 20s cel-shaded rooftop mystery short",
                    "--backend",
                    "wan22_apache",
                    "--apache-only",
                    "--out-dir",
                    tmp,
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=_clean_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p_live.returncode, 1, msg=p_live.stderr or p_live.stdout)
            live_sum = json.loads(p_live.stdout, parse_constant=_reject_nonfinite)
            self.assertEqual(live_sum["execution_mode"], "native_in_process")
            self.assertTrue(live_sum["native_engine_routed"])
            self.assertEqual(live_sum["render_status"], "blocked_dependency")
            self.assertFalse(live_sum["pixels_rendered"])
            self.assertFalse(live_sum["verified_pass"])
            self.assertTrue(live_sum["missing_dependencies"])
            self.assertNotIn("C:" + "\\" + "Users" + "\\", json.dumps(live_sum, allow_nan=False))


class TestVB05MemoryOrchestratorClean(unittest.TestCase):
    def test_no_demo_anchor_fallback_and_no_wheel_excluded_script_call(self) -> None:
        with self.assertRaises(ValueError):
            render_wish_block(
                {"h3_prompt": "test shot", "frames": 124},
                use_frame0_guide=True,
                dry_run=True,
            )

        with tempfile.TemporaryDirectory(prefix="koma_mo_") as tmp:
            fake_comfy = Path(tmp) / "fake_comfy"
            (fake_comfy / "python_embeded").mkdir(parents=True)
            (fake_comfy / "python_embeded" / "python.exe").write_bytes(b"exe")
            (fake_comfy / "ComfyUI").mkdir(parents=True)
            (fake_comfy / "ComfyUI" / "main.py").write_text("# stub\n", encoding="utf-8")
            out_dir = Path(tmp) / "out"
            res = render_wish_block(
                {"h3_prompt": "test shot", "frames": 124, "frame0_image": "explicit_anchor.png"},
                out_dir=out_dir,
                use_frame0_guide=True,
                comfy_dir=fake_comfy,
                dry_run=False,
            )
            self.assertEqual(res["status"], "blocked_dependency")
            self.assertIn("legacy_comfy_script_runner_removed", res["error"])
            self.assertTrue(Path(res["workflow_path"]).is_file())
            json.dumps(res, allow_nan=False)

        src = (REPO_ROOT / "koma_h3" / "runtime" / "memory_orchestrator.py").read_text(encoding="utf-8")
        self.assertNotIn("rain_station" + "_demo_anchor", src)
        self.assertNotIn("bench_h3" + "_roofline", src)


class TestVB12OpticsRepairRouting(unittest.TestCase):
    def test_optics_defects_route_to_rerender_camera_rig_never_inpaint(self) -> None:
        self.assertEqual(set(DEFECT_TO_REPAIR_ACTION.keys()), set(VALID_DEFECT_CODES))
        self.assertEqual(len(DEFECT_TO_REPAIR_ACTION), 21)
        adapter = SurgicalRepairAdapter()
        for code in OPTICS_DEFECT_CODES:
            self.assertEqual(DEFECT_TO_REPAIR_ACTION[code], "rerender_camera_rig")
            directive = route_defect(code, block_id="b01")
            self.assertEqual(directive.action, "rerender_camera_rig")
            self.assertNotEqual(directive.action, "fun_controlnet_masked_inpaint")
            self.assertTrue(directive.params.get("forbid_masked_inpaint_substitution"))
            self.assertEqual(adapter.route(code, block_id="b01"), "rerender_camera_rig")


class TestVB13BackendRegistryTruth(unittest.TestCase):
    def test_all_backends_have_explicit_status_and_planned_stubs_are_honest(self) -> None:
        self.assertFalse(hasattr(backend_registry, "_build_longlive_v2_dispatch"))
        for spec in DEFAULT_BACKEND_REGISTRY.list_specs():
            self.assertIn(spec.status, VALID_BACKEND_STATUSES)
            d = spec.to_dict()
            self.assertEqual(d["status"], spec.status)
            json.dumps(d, allow_nan=False)

        stub_ids = ("longlive_v2_apache", "ltx_2_5", "h3_ncnn_vulkan", "tela_cpp")
        for bid in stub_ids:
            spec = DEFAULT_BACKEND_REGISTRY.get(bid)
            self.assertEqual(spec.status, "planned_stub")
            self.assertFalse(spec.auto_eligible)
            out = build_backend_workflow(bid, manifest=None, prompt="test prompt")
            self.assertEqual(out["status"], "planned_stub")
            self.assertEqual(out["backend_id"], bid)
            self.assertFalse(out["workflow_available"])
            self.assertTrue(out["notes"])
            self.assertNotIn("Wan22ImageToVideoLatent", json.dumps(out, allow_nan=False))

        h3_ncnn = build_backend_workflow("h3_ncnn_vulkan", manifest=None, prompt="test")
        joined_notes = " ".join(h3_ncnn["notes"])
        self.assertIn("128 GB", joined_notes)
        self.assertIn("40.4s/step", joined_notes)
        self.assertEqual(select_backend("auto", vram_gb=8.0, apache_only=True).backend_id, "wan22_apache")


class TestVB21ConformalMinimumAuditWindow(unittest.TestCase):
    def test_min_armed_audits_prevents_hair_trigger_demotion(self) -> None:
        with self.assertRaises(ValueError):
            AuditedStoppingGate(min_armed_audits=4)

        gate = AuditedStoppingGate(
            delta=0.05,
            max_error_ucb=0.15,
            min_audit_samples=35,
            min_armed_audits=5,
        )
        scope = "well_calibrated_scope"
        for _ in range(35):
            state = gate.record_audit(scope, false_abort=False)
        self.assertEqual(state, "ARMED")
        self.assertEqual(gate.scope_summary(scope)["armed_n"], 0)
        self.assertLess(clopper_pearson_ucb(1, 36, 0.05), 0.15)

        # Single false abort post-arming with armed_n < 5 must NOT hair-trigger demote.
        self.assertEqual(gate.record_audit(scope, false_abort=True), "ARMED")
        self.assertEqual(gate.record_audit(scope, false_abort=False), "ARMED")
        self.assertEqual(gate.record_audit(scope, false_abort=False), "ARMED")
        self.assertEqual(gate.record_audit(scope, false_abort=False), "ARMED")
        # On the 5th post-arming audit, UCB(1, 5, 0.05) = 0.6574 > 0.15 -> demotes!
        self.assertEqual(gate.record_audit(scope, false_abort=False), "DEMOTED_TO_SHADOW")
        summary = gate.scope_summary(scope)
        self.assertEqual(summary["armed_n"], 5)
        self.assertEqual(summary["armed_k"], 1)
        self.assertEqual(summary["min_armed_audits"], 5)
        json.dumps(summary, allow_nan=False)

        # Clean post-arming audits remain ARMED indefinitely.
        clean_scope = "clean_scope"
        for _ in range(45):
            gate.record_audit(clean_scope, false_abort=False)
        self.assertEqual(gate.get_state(clean_scope), "ARMED")

        # Overall UCB breach still demotes promptly (20 clean + 1 false abort -> UCB > 0.15).
        tight_gate = AuditedStoppingGate(
            delta=0.05,
            max_error_ucb=0.15,
            min_audit_samples=20,
            min_armed_audits=5,
        )
        tight_scope = "tight_scope"
        for _ in range(20):
            tight_gate.record_audit(tight_scope, false_abort=False)
        self.assertEqual(tight_gate.get_state(tight_scope), "ARMED")
        self.assertGreater(clopper_pearson_ucb(1, 21, 0.05), 0.15)
        self.assertEqual(tight_gate.record_audit(tight_scope, false_abort=True), "DEMOTED_TO_SHADOW")


if __name__ == "__main__":
    unittest.main()
