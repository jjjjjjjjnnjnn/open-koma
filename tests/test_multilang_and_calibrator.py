"""Offline CPU tests for EN/ZH/DE/JA WishSpec parsing & conformal calibrator CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.harness.anytime_director import AnytimeDirector
from koma_h3.harness.conformal_calibrator import calibrate_from_jsonl
from koma_h3.wish_brain._intent_parser_core import parse_wish


class TestMultilangIntentParser(unittest.TestCase):
    def test_german_cel_anime_no_ai_look(self) -> None:
        spec = parse_wish("40 Sekunden Cel-Anime ohne KI-Look im Hochformat, innovativ und fesselnd")
        self.assertEqual(spec.detected_language, "de")
        self.assertEqual(spec.duration_s, 40.0)
        self.assertEqual(spec.aspect, "9:16")
        self.assertTrue(spec.intent_flags["jp_anime"])
        self.assertTrue(spec.intent_flags["zero_ai_slop"])
        self.assertTrue(spec.intent_flags["contest_innovation"])
        self.assertTrue(spec.intent_flags["viral"])
        self.assertIn("neonregen", spec.cliche_blacklist)
        self.assertIn("plastik-haut", spec.cliche_blacklist)
        self.assertGreaterEqual(spec.target_block_count, 3)
        self.assertLessEqual(spec.target_block_count, 6)

    def test_japanese_cel_anime_no_ai_feel(self) -> None:
        spec = parse_wish("40秒のセルアニメ短編、AI感なし、雨の夜の会話でバズる横画面4K")
        self.assertEqual(spec.detected_language, "ja")
        self.assertEqual(spec.duration_s, 40.0)
        self.assertEqual(spec.aspect, "16:9")
        self.assertEqual(spec.resolution, "4k")
        self.assertTrue(spec.intent_flags["jp_anime"])
        self.assertTrue(spec.intent_flags["zero_ai_slop"])
        self.assertTrue(spec.intent_flags["viral"])
        self.assertTrue(spec.intent_flags["dialogue_heavy"])
        self.assertTrue(spec.intent_flags["mystery_twist"])
        self.assertIn("サイバーパンク", spec.cliche_blacklist)
        self.assertIn("プラスチック肌", spec.cliche_blacklist)

    def test_english_and_chinese_minutes_and_flags(self) -> None:
        en = parse_wish("1m 10s viral anime contest mystery, zero-AI, 1080p")
        self.assertEqual(en.detected_language, "en")
        self.assertEqual(en.duration_s, 70.0)
        self.assertEqual(en.resolution, "1080p")
        self.assertTrue(en.intent_flags["viral"])
        self.assertTrue(en.intent_flags["contest_innovation"])
        self.assertTrue(en.intent_flags["zero_ai_slop"])

        de_min = parse_wish("1 Minute 20 Sekunden Kurzfilm im Querformat")
        self.assertEqual(de_min.detected_language, "de")
        self.assertEqual(de_min.duration_s, 80.0)
        self.assertEqual(de_min.aspect, "16:9")

        zh = parse_wish("做一个像世界渲染大赛一样有创新性、零AI味的40秒爆款短片")
        self.assertEqual(zh.detected_language, "zh")
        self.assertEqual(zh.duration_s, 40.0)
        self.assertTrue(zh.intent_flags["contest_innovation"])
        self.assertTrue(zh.intent_flags["zero_ai_slop"])
        self.assertTrue(zh.intent_flags["viral"])


class TestConformalCalibrator(unittest.TestCase):
    def test_disjoint_loss_calibration_and_ucb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "clips.jsonl"
            rows = (
                [{"score": x, "label": "good"} for x in (0.05, 0.08, 0.11, 0.13, 0.15, 0.18, 0.20, 0.22, 0.25, 0.27)]
                + [{"score": x, "label": "bad"} for x in (0.55, 0.58, 0.62, 0.66, 0.70, 0.74, 0.77, 0.80, 0.84, 0.89)]
            )
            data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")

            rep = calibrate_from_jsonl(data_path, alpha=0.10, delta=0.05)
            self.assertTrue(rep["disjoint_ok"])
            self.assertLess(rep["tau_accept"], rep["tau_abort"])
            self.assertEqual(rep["n_good"], 10)
            self.assertEqual(rep["n_bad"], 10)
            self.assertGreaterEqual(rep["false_abort_ucb"], rep["false_abort_rate"])
            self.assertLessEqual(rep["false_abort_ucb"], 1.0)
            self.assertGreaterEqual(rep["false_accept_ucb"], rep["false_accept_rate"])
            self.assertIsNotNone(rep["pruner_config"])

    def test_higher_is_better_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "scores.jsonl"
            out_path = Path(tmp) / "cal.json"
            rows = (
                [{"score": s, "label": True} for s in (0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.97)]
                + [{"score": s, "label": False} for s in (0.12, 0.18, 0.22, 0.28, 0.31, 0.35, 0.40, 0.44)]
            )
            data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    "-m",
                    "koma_h3.harness.conformal_calibrator",
                    "--input",
                    str(data_path),
                    "--alpha",
                    "0.10",
                    "--delta",
                    "0.05",
                    "--higher-is-better",
                    "--out",
                    str(out_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(saved["disjoint_ok"])
            self.assertTrue(saved["higher_is_better"])
            self.assertLess(saved["tau_accept"], saved["tau_abort"])

    def test_overlapping_distributions_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "overlap.jsonl"
            rows = (
                [{"score": 0.5, "label": "good"} for _ in range(5)]
                + [{"score": 0.5, "label": "bad"} for _ in range(5)]
            )
            data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
            rep = calibrate_from_jsonl(data_path, alpha=0.10, delta=0.05)
            self.assertFalse(rep["disjoint_ok"])
            self.assertIsNone(rep["pruner_config"])
            self.assertTrue(rep["separation_error"])


class TestBackendSelectionAndCLI(unittest.TestCase):
    def test_backend_flags_and_apache_only_guard(self) -> None:
        director = AnytimeDirector(studio_root=REPO_ROOT)
        res_apache = director.direct(
            "40 Sekunden Cel-Anime ohne KI-Look",
            backend="auto",
            apache_only=True,
            dry_run=True,
        )
        self.assertEqual(res_apache.selected_backend["backend_id"], "wan22_apache")
        self.assertTrue(res_apache.selected_backend["is_apache_only"])
        self.assertEqual(res_apache.selected_backend["frame_rule"], "4n+1")
        self.assertEqual(res_apache.sibling_backends["video_backend"], "wan22_apache")

        res_h3 = director.direct(
            "40秒のセルアニメ短編、AI感なし",
            backend="minimax_h3",
            apache_only=False,
            dry_run=True,
        )
        self.assertEqual(res_h3.selected_backend["backend_id"], "minimax_h3")
        self.assertEqual(res_h3.selected_backend["frame_rule"], "17k+5")

        with self.assertRaises(ValueError):
            director.direct("test", backend="minimax_h3", apache_only=True, dry_run=True)

    def test_cli_backend_flags_and_zero_torch(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        cli = REPO_ROOT / "scripts" / "wish.py"
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable, "-X", "utf8", "-B", str(cli),
                    "--legacy",
                    "--wish", "40 Sekunden Cel-Anime ohne KI-Look",
                    "--backend", "auto",
                    "--apache-only",
                    "--dry-run",
                    "--out-dir", tmp,
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            obj = json.loads(proc.stdout)
            self.assertTrue(obj["verified_pass"])
            self.assertEqual(obj["backend"], "wan22_apache")
            self.assertTrue(obj["apache_only"])
            self.assertEqual(obj["detected_language"], "de")

        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.wish_brain._intent_parser_core; "
            "import koma_h3.harness.conformal_calibrator; "
            "import koma_h3.harness.anytime_director; "
            "import scripts.wish; "
            "assert 'torch' not in sys.modules; "
            "print('ZERO_TORCH_OK')"
        )
        p2 = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=False,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr or p2.stdout)
        self.assertIn("ZERO_TORCH_OK", p2.stdout)


if __name__ == "__main__":
    unittest.main()
