"""Wave J packaging & CLI tests for `koma_h3.cli`, `scripts/wish.py`, and wheel integrity."""

from __future__ import annotations

import ast
import configparser
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON token rejected: {token}")


def _clean_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


class TestWaveJPackagingCLI(unittest.TestCase):
    def test_cli_version_module_and_parser(self) -> None:
        from koma_h3 import __version__

        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-m", "koma_h3.cli", "--version"],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("open-koma", proc.stdout)
        self.assertIn(__version__, proc.stdout)

    def test_doctor_json_zero_torch_and_offline_cache_scan(self) -> None:
        from koma_h3 import __version__

        with tempfile.TemporaryDirectory(prefix="koma_hf_cache_") as tmp:
            cache_dir = Path(tmp) / "hub"
            vox_snap = cache_dir / "models--openbmb--VoxCPM2" / "snapshots" / "rev1"
            vox_snap.mkdir(parents=True, exist_ok=True)
            (vox_snap / "config.json").write_text("{}", encoding="utf-8")

            wan_snap = cache_dir / "models--Wan-AI--Wan2.2-TI2V-5B" / "snapshots" / "rev1"
            wan_snap.mkdir(parents=True, exist_ok=True)
            (wan_snap / "weights.incomplete").write_bytes(b"partial")

            tmp_home = Path(tmp) / "empty_home"
            tmp_home.mkdir(parents=True, exist_ok=True)
            env = _clean_env(
                HF_HUB_CACHE=str(cache_dir),
                HF_HOME=str(Path(tmp) / "missing_home"),
                HOME=str(tmp_home),
                USERPROFILE=str(tmp_home),
            )
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", "-m", "koma_h3.cli", "doctor", "--json"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            report = json.loads(proc.stdout, parse_constant=_reject_nonfinite)
            self.assertEqual(report["command"], "doctor")
            self.assertEqual(report["open_koma_version"], __version__)
            self.assertFalse(report["torch_loaded"])
            self.assertFalse(report["gpu"]["torch_cuda_called"])
            self.assertTrue(report["gpu"]["cuda_visible_devices_disabled"])
            self.assertTrue(report["local_models"]["offline_only"])

            expected_deps = {
                "numpy",
                "scipy",
                "cv2",
                "PIL",
                "torch",
                "diffusers",
                "voxcpm",
                "qwen_tts",
                "spandrel",
                "onnxruntime",
            }
            self.assertEqual(set(report["optional_dependencies"].keys()), expected_deps)

            targets = report["local_models"]["targets"]
            self.assertTrue(targets["VoxCPM2"]["found"])
            self.assertTrue(targets["VoxCPM2"]["has_complete_snapshot"])
            self.assertTrue(targets["Wan2.2-TI2V-5B"]["found"])
            self.assertFalse(targets["Wan2.2-TI2V-5B"]["has_complete_snapshot"])
            self.assertIn("Qwen3-TTS", targets)
            self.assertIn("Qwen3.5", targets)

            # Confirm zero heavy imports occurred even in a fresh module check.
            probe = (
                "import sys; "
                f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "from koma_h3.cli import collect_doctor_report; "
                "r = collect_doctor_report(); "
                "assert r['torch_loaded'] is False; "
                "banned = ('torch', 'diffusers', 'PIL', 'cv2', 'voxcpm', 'qwen_tts', 'spandrel', 'onnxruntime'); "
                "leaked = [m for m in banned if m in sys.modules]; "
                "assert not leaked, f'leaked={leaked}'; "
                "print('DOCTOR_CLEAN_OK')"
            )
            p2 = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", "-c", probe],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr or p2.stdout)
            self.assertIn("DOCTOR_CLEAN_OK", p2.stdout)

    def test_doctor_uses_find_spec_and_plain_text_output(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-m", "koma_h3.cli", "doctor"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        out = proc.stdout
        self.assertIn("[doctor] open-koma=", out)
        self.assertIn("ffmpeg_available=", out)
        self.assertIn("torch_loaded=False", out)

    def test_wish_dry_run_backward_compat_and_cwd_safe_out_dir(self) -> None:
        from koma_h3 import cli

        with tempfile.TemporaryDirectory(prefix="koma_cwd_") as tmp:
            cwd_path = Path(tmp)
            with mock.patch.object(Path, "cwd", return_value=cwd_path):
                out_dir = cli._default_out_dir("test wish")
            self.assertTrue(str(out_dir).startswith(str(cwd_path)))

            wish_text = "Create a 20s cel-shaded rain station mystery short"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    "-m",
                    "koma_h3.cli",
                    "--wish",
                    wish_text,
                    "--backend",
                    "wan22_apache",
                    "--apache-only",
                    "--dry-run",
                    "--json",
                ],
                cwd=str(cwd_path),
                env=_clean_env(PYTHONPATH=str(REPO_ROOT)),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            summary = json.loads(proc.stdout, parse_constant=_reject_nonfinite)
            self.assertTrue(summary["verified_pass"])
            self.assertEqual(summary["backend"], "wan22_apache")
            self.assertEqual(summary["external_daemons_called"], 0)
            with mock.patch.object(Path, "cwd", return_value=cwd_path):
                expected_hero = cli._default_out_dir(wish_text) / "hero_package.json"
            self.assertTrue(expected_hero.is_file(), f"Missing {expected_hero}")
            self.assertEqual(summary["hero_package_path"], "hero_package.json")

    def test_scripts_wish_slim_wrapper_reexports(self) -> None:
        from koma_h3 import cli
        import scripts.wish as wish_wrapper

        self.assertIs(wish_wrapper.build_arg_parser, cli.build_arg_parser)
        self.assertIs(wish_wrapper._summarize, cli._summarize)
        self.assertIs(wish_wrapper._default_out_dir, cli._default_out_dir)

        with tempfile.TemporaryDirectory(prefix="koma_wish_wrap_") as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(REPO_ROOT / "scripts" / "wish.py"),
                    "--wish",
                    "Create a 20s cel-shaded rooftop mystery short",
                    "--dry-run",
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
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            summary = json.loads(proc.stdout, parse_constant=_reject_nonfinite)
            self.assertTrue(summary["verified_pass"])
            self.assertEqual(summary["execution_path"], "v3")

    def test_static_hygiene_cli_and_wrapper(self) -> None:
        banned_top = {"torch", "diffusers", "PIL", "cv2", "voxcpm", "qwen_tts", "spandrel", "onnxruntime"}
        for rel in ("koma_h3/cli.py", "scripts/wish.py"):
            fp = REPO_ROOT / rel
            raw = fp.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {rel}")
            self.assertNotIn(b"\r", raw, f"CR found in {rel}")
            tree = ast.parse(raw.decode("utf-8"), filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], banned_top, rel)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned_top, rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in ("dump", "dumps") and isinstance(node.func.value, ast.Name) and node.func.value.id == "json":
                        kw = {k.arg: k.value for k in node.keywords if k.arg}
                        self.assertIn("allow_nan", kw, f"Missing allow_nan=False in {rel}:{node.lineno}")
                        self.assertIsInstance(kw["allow_nan"], ast.Constant)
                        self.assertIs(kw["allow_nan"].value, False)

    def test_wheel_excludes_scripts_and_exposes_cli_entrypoints(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_wheel_test_") as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src"
            wheel_dir = tmp_path / "wheels"
            src_dir.mkdir()
            wheel_dir.mkdir()

            for fname in ("pyproject.toml", "README.md", "LICENSE", "NOTICE"):
                shutil.copy2(REPO_ROOT / fname, src_dir / fname)
            shutil.copytree(
                REPO_ROOT / "koma_h3",
                src_dir / "koma_h3",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            shutil.copytree(
                REPO_ROOT / "scripts",
                src_dir / "scripts",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-deps",
                    "--no-build-isolation",
                    "--wheel-dir",
                    str(wheel_dir),
                    str(src_dir),
                ],
                env=_clean_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            wheels = list(wheel_dir.glob("*.whl"))
            self.assertEqual(len(wheels), 1, f"Expected 1 wheel, got {wheels}")

            with zipfile.ZipFile(wheels[0], "r") as zf:
                names = zf.namelist()
                self.assertGreater(len(names), 10)
                scripts_entries = [n for n in names if n.startswith("scripts/") or n == "scripts"]
                self.assertEqual(scripts_entries, [], f"Top-level scripts leaked into wheel: {scripts_entries}")
                self.assertIn("koma_h3/cli.py", names)

                ep_names = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
                self.assertEqual(len(ep_names), 1)
                ep_text = zf.read(ep_names[0]).decode("utf-8")
                cp = configparser.ConfigParser()
                cp.read_string(ep_text)
                self.assertEqual(cp.get("console_scripts", "open-koma"), "koma_h3.cli:main")
                self.assertEqual(cp.get("console_scripts", "koma-wish"), "koma_h3.cli:main")

                meta_names = [n for n in names if n.endswith(".dist-info/METADATA")]
                self.assertEqual(len(meta_names), 1)
                meta_text = zf.read(meta_names[0]).decode("utf-8")
                self.assertIn("Classifier: Development Status :: 3 - Alpha", meta_text)
                self.assertIn("Requires-Dist: numpy>=1.24", meta_text)
                for extra in ("native", "voice", "audio", "media", "dev"):
                    self.assertIn(f"Provides-Extra: {extra}", meta_text)
                # Core dependency section (lines without "; extra ==") must not require torch.
                core_reqs = [
                    ln for ln in meta_text.splitlines()
                    if ln.startswith("Requires-Dist: ") and "extra ==" not in ln
                ]
                self.assertFalse(any("torch" in ln.lower() for ln in core_reqs), core_reqs)


if __name__ == "__main__":
    unittest.main()
