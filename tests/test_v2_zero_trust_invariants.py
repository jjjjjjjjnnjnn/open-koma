"""Zero-trust auditor invariant tests using synthetic poison fixtures."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDITOR_PATH = REPO_ROOT / "scripts" / "zero_trust_audit.py"
_SPEC = importlib.util.spec_from_file_location("zero_trust_audit", AUDITOR_PATH)
assert _SPEC and _SPEC.loader
zta = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(zta)


def _write_clean_repo(root: Path) -> None:
    (root / "koma_h3" / "critic").mkdir(parents=True, exist_ok=True)
    (root / "koma_h3" / "harness").mkdir(parents=True, exist_ok=True)
    (root / "koma_h3" / "runtime").mkdir(parents=True, exist_ok=True)
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_bytes(b'[project]\nname = "demo"\n')
    (root / "koma_h3" / "__init__.py").write_bytes(b'"""pkg"""\n')
    (root / "koma_h3" / "cli.py").write_bytes(b'"""cli"""\n')
    (root / "koma_h3" / "contracts_types").mkdir(parents=True, exist_ok=True)
    (root / "koma_h3" / "contracts_types" / "defect_types.py").write_bytes(
        b'OPTICS_DEFECT_CODES: frozenset[str] = frozenset({"DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE"})\n'
    )
    (root / "koma_h3" / "harness" / "surgical_repair.py").write_bytes(
        b'DEFECT_TO_REPAIR_ACTION: dict[str, str] = {\n'
        b'    "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE": "rerender_camera_rig",\n'
        b'}\n'
    )
    (root / "koma_h3" / "runtime" / "backend_registry.py").write_bytes(
        b'def register_all(reg):\n'
        b'    reg.register(VideoBackendSpec(backend_id="wan22", status="ready"), builder=lambda: None)\n'
        b'    reg.register(VideoBackendSpec(backend_id="stub_x", status="planned_stub"))\n'
    )
    (root / "config" / "ok.json").write_bytes(b'{"a": 1}\n')


class ZeroTrustAuditorTests(unittest.TestCase):
    def test_auditor_module_size_and_clean_baseline_fixture(self) -> None:
        loc = len(AUDITOR_PATH.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 480, f"zero_trust_audit.py must be <=480 LOC, got {loc}")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            rep = zta.run_audit(root=root, mode="strict", phase=1, skip_subprocess=True)
            self.assertEqual(rep["status"], "PASS", rep["active_errors"])
            rep_p2 = zta.run_audit(root=root, mode="strict", phase=2, skip_subprocess=True)
            self.assertEqual(rep_p2["status"], "FAIL")
            self.assertIn("missing_phase2_modules:4", rep_p2["active_errors"])

    def test_poison_local_path_and_internal_repo_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            bad_path = "C:\\" + "Users" + "\\alice\\secret.png"
            bad_repo = "video" + "_" + "studio"
            (root / "koma_h3" / "bad.py").write_bytes(
                f'P = r"{bad_path}"\nR = "{bad_repo}"\n'.encode("utf-8")
            )
            rep = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)
            self.assertEqual(rep["status"], "FAIL")
            self.assertGreaterEqual(rep["violation_counts"]["local_user_paths"], 1)
            self.assertGreaterEqual(rep["violation_counts"]["internal_repo_leaks"], 1)

    def test_poison_bom_crlf_and_nonfinite_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            (root / "koma_h3" / "bom.py").write_bytes(b"\xef\xbb\xbfx = 1\r\n")
            (root / "config" / "nan.json").write_bytes(b'{"x": NaN}\n')
            (root / "koma_h3" / "nan_dump.py").write_bytes(b"import json\ns = json.dumps({'a': 1}, allow_nan=True)\n")
            rep = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)
            self.assertEqual(rep["violation_counts"]["encoding_issues"], 1)
            self.assertEqual(rep["violation_counts"]["json_config_issues"], 1)
            self.assertEqual(rep["violation_counts"]["json_allow_nan_true"], 1)

    def test_poison_banned_tokens_vs_blocklist_tuple(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            tok_if = "insightface" + "_det"
            tok_sa3 = "sageattn3" + "_blackwell"
            tok_demo = "rain_station" + "_demo_anchor"
            (root / "koma_h3" / "block.py").write_bytes(
                f'FORBIDDEN_ITEMS = ("{tok_if}", "{tok_sa3}", "{tok_demo}")\n'.encode("utf-8")
            )
            rep_ok = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)
            self.assertEqual(rep_ok["status"], "PASS", rep_ok["active_errors"])
            (root / "koma_h3" / "leak.py").write_bytes(
                f'A = "{tok_if}"\nATTN = "{tok_sa3}"\nIMG = "{tok_demo}"\n'.encode("utf-8")
            )
            rep_bad = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)
            self.assertEqual(rep_bad["violation_counts"]["banned_tokens"], 2)
            self.assertEqual(rep_bad["violation_counts"]["sageattn3_defaults"], 1)

    def test_poison_ref_audios_slice_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            (root / "koma_h3" / "ok_ref.py").write_bytes(b"def f(ref_audios):\n    return (ref_audios or [])[:3]\n")
            self.assertEqual(zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)["status"], "PASS")
            (root / "koma_h3" / "bad_ref.py").write_bytes(b"def f(ref_audios):\n    return (ref_audios or [])[:4]\n")
            rep = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)
            self.assertEqual(rep["violation_counts"]["ref_audios_overflow"], 1)

    def test_poison_optics_missing_and_inpaint_routing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            (root / "koma_h3" / "harness" / "surgical_repair.py").write_bytes(
                b"DEFECT_TO_REPAIR_ACTION: dict[str, str] = {}\n"
            )
            rep_miss = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)
            self.assertEqual(rep_miss["violation_counts"]["optics_mapping_issues"], 1)
            (root / "koma_h3" / "harness" / "surgical_repair.py").write_bytes(
                b'DEFECT_TO_REPAIR_ACTION: dict[str, str] = {\n'
                b'    "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE": "fun_controlnet_masked_inpaint",\n'
                b'}\n'
            )
            rep_inp = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)
            self.assertEqual(rep_inp["optics_mapping_issues"][0]["issue"], "routed_to_masked_inpaint")

    def test_poison_critic_silent_except_inline_worker_and_dups(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            (root / "koma_h3" / "critic" / "c.py").write_bytes(
                b"def a():\n    try:\n        open('x')\n    except FileNotFoundError:\n        pass\n"
                b"def b():\n    try:\n        open('y')\n    except FileNotFoundError:\n        return []\n"
            )
            (root / "koma_h3" / "runtime" / "w.py").write_bytes(
                b'_WORKER_BAD_SRC = (\n'
                b'    "a\\n"\n    "b\\n"\n    "c\\n"\n    "d\\n"\n    "e\\n"\n'
                b')\n'
                b'import subprocess\nsubprocess.run(["python", "-c", "print(1)"])\n'
            )
            (root / "koma_h3" / "c1.py").write_bytes(b"MASTER_SAMPLE_RATE_HZ = 48000\n")
            (root / "koma_h3" / "c2.py").write_bytes(b"MASTER_SAMPLE_RATE_HZ = 32000\n")
            (root / "koma_h3" / "big.py").write_bytes(b"x = 1\n" * 560)
            rep = zta.run_audit(root=root, mode="strict", phase=1, skip_subprocess=True)
            self.assertEqual(rep["violation_counts"]["critic_silent_except_pass"], 2)
            self.assertEqual(rep["violation_counts"]["inline_workers"], 2)
            self.assertEqual(rep["violation_counts"]["duplicate_constants"], 1)
            self.assertEqual(rep["koma_files_over_550_loc_count"], 1)

    def test_poison_backend_missing_builder_and_fake_alias(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            (root / "koma_h3" / "runtime" / "backend_registry.py").write_bytes(
                b"def _build_longlive_v2_dispatch():\n"
                b"    return _build_wan22_apache_dispatch()\n"
                b"def register_all(reg):\n"
                b'    reg.register(VideoBackendSpec(backend_id="ghost"))\n'
            )
            rep = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=True)
            self.assertEqual(rep["violation_counts"]["backend_missing_builder"], 1)
            self.assertEqual(rep["violation_counts"]["backend_fake_alias"], 1)

    def test_poison_top_level_heavy_import_and_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            (root / "koma_h3" / "heavy.py").write_bytes(b"from PIL import Image\n")
            out_path = root / "out.json"
            rc_base = zta.main(["--root", str(root), "--mode", "baseline", "--phase", "3", "--skip-subprocess", "--out", str(out_path)])
            rc_strict = zta.main(["--root", str(root), "--strict", "--phase", "3", "--skip-subprocess"])
            self.assertEqual(rc_base, 0)
            self.assertEqual(rc_strict, 1)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["violation_counts"]["top_level_heavy_imports"], 1)
            self.assertFalse(out_path.read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r", out_path.read_bytes())

    def test_self_audit_clean_subprocess_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_repo(root)
            rep = zta.run_audit(root=root, mode="strict", phase=0, skip_subprocess=False)
            self.assertTrue(rep["subprocess_import_check"]["ok"], rep["subprocess_import_check"])


if __name__ == "__main__":
    unittest.main()
