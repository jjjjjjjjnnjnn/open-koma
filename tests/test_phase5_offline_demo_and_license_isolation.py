# SPDX-License-Identifier: Apache-2.0
"""Phase 5 offline demo verification and ComfyUI copyleft/license AST isolation checks."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = REPO_ROOT / "examples" / "demos" / "beat_pop_mv_demo" / "build_demo.py"
DEMO_BUNDLE = REPO_ROOT / "examples" / "demos" / "beat_pop_mv_demo" / "production_bundle.json"
BEAT_PRESET = REPO_ROOT / "presets" / "beat_pop_mv_v1" / "preset.json"
QA_SCRIPT = REPO_ROOT / "scripts" / "open_koma_qa.py"
BRIDGE_MANIFEST = REPO_ROOT / "integrations" / "comfyui_copyleft_bridge" / "bridge_manifest.json"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _reject_const(tok: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON token rejected: {tok}")


class TestPhase5OfflineDemoAndLicenseIsolation(unittest.TestCase):
    def test_demo_verify_only_and_no_forbidden_heavy_imports(self) -> None:
        code = (
            "import sys, runpy;"
            f"sys.argv = [{str(DEMO_SCRIPT)!r}, '--verify-only', '--json'];"
            "rc = 0\n"
            "try:\n"
            f"    runpy.run_path({str(DEMO_SCRIPT)!r}, run_name='__main__')\n"
            "except SystemExit as e:\n"
            "    rc = int(e.code or 0)\n"
            "bad = sorted(m for m in ('torch', 'cv2', 'PIL', 'scipy') if m in sys.modules);"
            "assert rc == 0, f'demo exit rc={rc}';"
            "assert not bad, f'forbidden heavy imports loaded: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env=_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        rep = json.loads(proc.stdout, parse_constant=_reject_const)
        self.assertTrue(rep["passed"], msg=str(rep))
        self.assertTrue(rep["wcag_passed"])
        self.assertTrue(rep["bundle_preflight_passed"])
        self.assertTrue(rep["self_test"]["tome_and_hitstop"]["passed"])
        self.assertEqual(rep["self_test"]["sharpen_filter"]["vf"], "cas=0.28:planes=1")
        self.assertTrue(rep["self_test"]["cut_audio_continuity"]["passed"])
        self.assertTrue(rep["self_test"]["audio_gravity_and_space"]["passed"])

    def test_saved_demo_bundle_passes_open_koma_qa_apache_only(self) -> None:
        self.assertTrue(DEMO_BUNDLE.is_file(), "production_bundle.json missing")
        proc = subprocess.run(
            [
                sys.executable, "-X", "utf8", "-B", str(QA_SCRIPT),
                "--bundle", str(DEMO_BUNDLE),
                "--preset", str(BEAT_PRESET),
                "--apache-only",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        rep = json.loads(proc.stdout, parse_constant=_reject_const)
        self.assertTrue(rep["passed"])

    def test_bridge_manifest_strict_json_and_isolation_flags(self) -> None:
        raw = BRIDGE_MANIFEST.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_const)
        self.assertTrue(data["wheel_excluded"])
        self.assertFalse(data["imported_by_koma_h3"])
        allowed_modes = {"http_json_only", "subprocess_only", "external_weights_only"}
        self.assertEqual(set(data["allowed_isolation_modes"]), allowed_modes)
        self.assertGreaterEqual(len(data["components"]), 7)
        for comp in data["components"]:
            self.assertIn(comp["isolation_mode"], allowed_modes)
            self.assertTrue(comp["wheel_excluded"])
            self.assertFalse(comp["imported_by_koma_h3"])
            self.assertFalse(comp["bundled_in_repo"])

    def test_koma_h3_ast_zero_copyleft_or_comfyui_imports(self) -> None:
        banned = {"integrations", "comfy", "folder_paths", "nodes"}
        for fp in sorted((REPO_ROOT / "koma_h3").rglob("*.py")):
            tree = ast.parse(fp.read_text(encoding="utf-8"), fp.as_posix())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], banned, f"{fp.as_posix()}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned, f"{fp.as_posix()}:{node.lineno} imports {node.module}")
                elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    is_dyn = (isinstance(node.func, ast.Name) and node.func.id == "__import__") or (
                        isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
                    )
                    if is_dyn:
                        self.assertNotIn(node.args[0].value.split(".")[0], banned, f"{fp.as_posix()}:{node.lineno} dynamically imports {node.args[0].value}")

    def test_build_demo_pure_stdlib_import_determinism_and_h3_region_gate(self) -> None:
        # Pure stdlib when imported as module (zero numpy/torch/cv2/PIL/scipy).
        demo_dir = str(DEMO_SCRIPT.parent)
        code = (
            "import sys;"
            f"sys.path.insert(0, {demo_dir!r});"
            "import build_demo;"
            "bad = sorted(m for m in ('numpy', 'torch', 'cv2', 'PIL', 'scipy') if m in sys.modules);"
            "assert not bad, f'heavy imports loaded at module import: {bad}'"
        )
        imp = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, check=False)
        self.assertEqual(imp.returncode, 0, msg=imp.stderr or imp.stdout)

        # Byte-for-byte determinism check on production_bundle.json.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            gen = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", str(DEMO_SCRIPT), "--out", str(tdp), "--json"],
                cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(gen.returncode, 0, msg=gen.stdout + gen.stderr)
            self.assertEqual((tdp / "production_bundle.json").read_bytes(), DEMO_BUNDLE.read_bytes())

            # --h3-opt-in without --region and with --region EU must fail closed.
            for bad_args in (["--h3-opt-in", "--verify-only", "--json"], ["--h3-opt-in", "--region", "EU", "--verify-only", "--json"]):
                br = subprocess.run(
                    [sys.executable, "-X", "utf8", "-B", str(DEMO_SCRIPT), *bad_args],
                    cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
                )
                self.assertEqual(br.returncode, 1, msg=f"expected exit 1 for {bad_args}: {br.stdout}")

            # --h3-opt-in --region CN --out <tmp> writes production_bundle.h3_opt_in.json only.
            opt_dir = tdp / "opt_in"
            ok = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", str(DEMO_SCRIPT), "--h3-opt-in", "--region", "CN", "--out", str(opt_dir), "--json"],
                cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(ok.returncode, 0, msg=ok.stdout + ok.stderr)
            self.assertTrue((opt_dir / "production_bundle.h3_opt_in.json").is_file())
            self.assertFalse((opt_dir / "production_bundle.json").exists())
            od = json.loads(ok.stdout, parse_constant=_reject_const)
            self.assertEqual(od["backend_id"], "minimax_h3_a2")
            self.assertEqual(od["license_policy"], "regional_community_opt_in")
            self.assertEqual(od["region"], "CN")
            self.assertIn("<Picture 1>", od["comfyui_prompt_preview"]["prompt"])


if __name__ == "__main__":
    unittest.main()
