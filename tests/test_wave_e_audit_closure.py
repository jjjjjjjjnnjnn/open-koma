"""Wave E audit closure regression suite (pure CPU, zero external daemons)."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.critic.verifier_fuzzer import run_critic_fuzz_gate, run_wave_d_fuzz_gate
from koma_h3.harness.anytime_director import AnytimeDirector
from koma_h3.harness.flywheel_exporter import _load_pii_regexes
from koma_h3.runtime.native_engine import NativeFilmEngine
from koma_h3.runtime.native_llm import NativeLocalCreativeWriter

_BANNED_SLOP_TERMS: tuple[str, ...] = (
    "全方位",
    "一站式",
    "颠覆",
    "赋能",
    "重磅",
    "无缝集成",
    "开启新篇章",
    "revolutionize",
    "game-changer",
    "seamless",
    "comprehensive",
    "empower",
    "delve",
    "usher in",
)

_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


class TestWaveEAuditClosure(unittest.TestCase):
    def test_flywheel_blocklist_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_fw_") as td:
            missing = Path(td) / "missing_blocklist.json"
            fallback_pats = _load_pii_regexes(missing)
            self.assertIsInstance(fallback_pats, list)
            self.assertGreater(len(fallback_pats), 0)

            bad_json = Path(td) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8", newline="\n")
            with self.assertRaises(ValueError):
                _load_pii_regexes(bad_json)

            non_obj = Path(td) / "list.json"
            non_obj.write_text('["not", "a", "dict"]\n', encoding="utf-8", newline="\n")
            with self.assertRaises(ValueError):
                _load_pii_regexes(non_obj)

    def test_native_llm_records_last_load_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_gguf_") as td:
            fake_gguf = Path(td) / "tiny_fake.gguf"
            fake_gguf.write_bytes(b"NOT_A_REAL_GGUF")
            writer = NativeLocalCreativeWriter(gguf_path=fake_gguf, backend="llama_cpp")
            prose = writer.draft_creative_treatment("黄鼠狼讨封成财神")
            self.assertTrue(prose.strip())
            self.assertTrue(writer.last_load_error.strip())
            self.assertEqual(writer.writer_kind, "native_deterministic_fallback")

    def test_native_engine_honesty_and_wave_e1_wiring(self) -> None:
        out = NativeFilmEngine().run_wish_native(
            "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
            backend="wan22_apache",
            apache_only=True,
            dry_run=True,
        )
        self.assertEqual(out["render_status"], "plan_only")
        self.assertFalse(out["pixels_rendered"])
        self.assertFalse(out["in_process_dit_available"])
        for key in (
            "narrative_rope_schedule",
            "temporal_prompt_windows",
            "timeline_duration_ledger",
            "risk_segment_first_idx",
            "packaging_audit",
            "native_llm_load_error",
        ):
            self.assertIn(key, out)
        json.dumps(out, ensure_ascii=False, allow_nan=False)

    def test_anytime_director_and_ir_wave_e1_exports(self) -> None:
        ad = AnytimeDirector()
        res = ad.direct(
            "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
            backend="wan22_apache",
            apache_only=True,
            dry_run=True,
        )
        d = res.to_dict()
        self.assertIn("native_engine_plan", d)
        self.assertEqual(d["native_engine_plan"]["render_status"], "plan_only")
        self.assertIn("active_dialect_prompts", d["director_ir"])
        self.assertIn("generation_units", d["director_ir"])
        g6_diag = (d["director_ir"].get("story_critic") or {}).get("diagnostics") or {}
        self.assertIn("chinese_spoken_craft", g6_diag)
        json.dumps(d, ensure_ascii=False, allow_nan=False)

    def test_de_and_ja_wish_cli_classification_and_titles(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["PYTHONIOENCODING"] = "utf-8"
        cases = (
            ("Ein 20-sekundiger Cel-Anime-Kurzfilm ueber einen Fuchs mit Laterne", "folklore_irony_satire"),
            ("20秒のセル画調アニメ短編、黒猫とマイクのほのぼの掛け合い、AI感ゼロ", "intimate_pov_micro_acting"),
        )
        for wish_text, expected_arch in cases:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(REPO_ROOT / "scripts" / "wish.py"),
                    "--legacy",
                    "--wish",
                    wish_text,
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
            payload = json.loads(proc.stdout)
            self.assertEqual(payload.get("archetype"), expected_arch)
            self.assertEqual(payload.get("external_daemons_called"), 0)
            title = str(payload.get("title_zh") or "")
            self.assertNotIn("sekundiger Left for Ein", title)
            self.assertNotIn("短編留给猫", title)

    def test_combined_and_wave_d_fuzz_gates(self) -> None:
        wd = run_wave_d_fuzz_gate()
        self.assertEqual(wd["awe"], 0.0)
        self.assertEqual(wd["false_rejects"], 0)
        self.assertTrue(wd["all_passed"])
        self.assertFalse(wd["torch_loaded"])
        self.assertGreaterEqual(wd["exploits_total"], 9)
        self.assertGreaterEqual(wd["benign_total"], 6)

        full = run_critic_fuzz_gate()
        self.assertEqual(full["awe"], 0.0)
        self.assertEqual(full["false_rejects"], 0)
        self.assertTrue(full["all_passed"])
        self.assertIn("wave_d_fuzz", full)
        self.assertTrue(full["wave_d_fuzz"]["all_passed"])
        self.assertFalse(full["wave_d_fuzz"]["torch_loaded"])

    def test_all_json_dumps_enforce_allow_nan_false(self) -> None:
        targets = list((REPO_ROOT / "koma_h3").rglob("*.py")) + [REPO_ROOT / "scripts" / "bench_h3_roofline.py"]
        missing: list[str] = []
        for path in sorted(targets):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "json"
                        and node.func.attr in ("dump", "dumps")
                    ):
                        has_guard = any(
                            kw.arg == "allow_nan"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is False
                            for kw in node.keywords
                        )
                        if not has_guard:
                            missing.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{node.lineno}")
        self.assertEqual(missing, [], f"json.dump/dumps missing allow_nan=False: {missing}")

    def test_docs_links_and_anti_slop(self) -> None:
        docs = (
            REPO_ROOT / "README.md",
            REPO_ROOT / "README.zh-CN.md",
            REPO_ROOT / "README.de.md",
            REPO_ROOT / "README.ja.md",
            REPO_ROOT / "ARCHITECTURE.md",
            REPO_ROOT / "docs" / "huggingface" / "HF_README.md",
        )
        broken: list[str] = []
        slop_hits: list[str] = []
        for doc in docs:
            self.assertTrue(doc.is_file(), f"Missing doc: {doc}")
            raw = doc.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {doc.name}")
            self.assertNotIn(b"\r", raw, f"CR in {doc.name}")
            text = raw.decode("utf-8")
            low = text.lower()
            for term in _BANNED_SLOP_TERMS:
                if term.lower() in low:
                    slop_hits.append(f"{doc.relative_to(REPO_ROOT).as_posix()}:{term}")
            for match in _MD_LINK_RE.finditer(text):
                href = match.group(1).strip().split("#", 1)[0].split("?", 1)[0]
                if not href or href.startswith(("http://", "https://", "mailto:", "data:")):
                    continue
                resolved = (doc.parent / href).resolve()
                if not resolved.exists():
                    broken.append(f"{doc.relative_to(REPO_ROOT).as_posix()}->{href}")
        self.assertEqual(broken, [], f"Broken relative markdown links: {broken}")
        self.assertEqual(slop_hits, [], f"Anti-slop banned terms detected: {slop_hits}")

    def test_hf_readme_image_urls_resolve_at_repo_root(self) -> None:
        hf_doc = REPO_ROOT / "docs" / "huggingface" / "HF_README.md"
        text = hf_doc.read_text(encoding="utf-8")
        srcs = re.findall(r'<img[^>]+src="([^"]+)"', text)
        prefix = "https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/"
        resolved_hits: list[str] = []
        bad_srcs: list[str] = []
        for src in srcs:
            if "img.shields.io/" in src:
                continue
            if "../" in src or "/raw/main/docs/images/" in src:
                bad_srcs.append(src)
                continue
            if src.startswith(prefix):
                fname = src[len(prefix) :].split("?", 1)[0].split("#", 1)[0]
                if not (REPO_ROOT / "docs" / "images" / fname).is_file():
                    bad_srcs.append(f"missing_local_image:{fname}")
                resolved_hits.append(fname)
            else:
                bad_srcs.append(f"unexpected_src:{src}")
        self.assertEqual(bad_srcs, [], f"Invalid HF_README image src values: {bad_srcs}")
        self.assertGreaterEqual(len(resolved_hits), 10)


if __name__ == "__main__":
    unittest.main()
