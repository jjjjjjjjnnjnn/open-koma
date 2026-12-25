"""v2.1 Track F tests: WishToVideoPipeline E2E, GGUF filter, wish variation & CLI flags."""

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

from koma_h3.cli import build_arg_parser
from koma_h3.runtime.native_llm import discover_local_gguf_models, is_creative_text_gguf
from koma_h3.runtime.wish_pipeline import APACHE_ONLY_VIDEO_BACKEND, WishToVideoPipeline
from koma_h3.wish_brain._story_room_offline import DeterministicCreativeWriter


class TestV21WishPipelineE2E(unittest.TestCase):
    def test_local_gguf_filter_excludes_non_creative_models(self) -> None:
        bad = (
            "mmproj-qwen-vl.gguf", "qwen-image-edit.gguf", "flux-dev-q4.gguf",
            "sdxl_base.gguf", "wan2.2-ti2v.gguf", "minimax_h3_ref2va.gguf",
            "decision-tree.gguf", "hy-mt-7b.gguf", "translate-zh-en.gguf",
            "bge-embed-m3.gguf", "bge-rerank.gguf", "clip-vit.gguf", "siglip-so400m.gguf",
        )
        for name in bad:
            self.assertFalse(is_creative_text_gguf(name), name)
        self.assertTrue(is_creative_text_gguf("Qwen3.5-9B-Q4_K_M.gguf"))
        self.assertTrue(is_creative_text_gguf("Qwen3-8B-Q4_K_M.gguf"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for name in (*bad, "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3-8B-Q4_K_M.gguf"):
                (p / name).write_bytes(b"gguf")
            found = discover_local_gguf_models(search_dirs=[p], include_default_dirs=False)
            names = [f.name for f in found]
            self.assertEqual(sorted(names), ["Qwen3-8B-Q4_K_M.gguf", "Qwen3.5-9B-Q4_K_M.gguf"])

    def test_offline_writer_produces_distinct_wish_specific_output(self) -> None:
        w = DeterministicCreativeWriter()
        d1 = w.draft_creative_treatment("深夜拉面馆里女孩摔下陶瓷碗识破对手谎言的15秒反转短片", block_count=6, language="zh")
        d2 = w.draft_creative_treatment("屋顶风筝线缠住铜铃铛触发童年秘密的15秒反转短片", block_count=6, language="zh")
        self.assertNotEqual(d1, d2)
        self.assertNotEqual(d1.splitlines()[0], d2.splitlines()[0])

    def test_mocked_e2e_pipeline_and_surgical_single_shot_retry(self) -> None:
        calls: list[tuple[str, int]] = []
        def _video(shot: dict, _out: Path, attempt: int) -> dict:
            calls.append((shot["shot_id"], attempt))
            return {"shot_id": shot["shot_id"], "backend_route": shot["backend_route"], "attempt": attempt, "status": "ok"}

        def _gate(bundles: list[dict]) -> dict:
            s2 = next(b for b in bundles if b["shot_id"] == "S02")
            if int(s2.get("attempt", 0)) < 1:
                return {"overall_status": "FAIL", "overall_pass": False, "defects": [{"shot_id": "S02", "defect_code": "mid_utterance_mouth_freeze"}]}
            return {"overall_status": "PASS", "overall_pass": True, "defects": []}

        pipe = WishToVideoPipeline(video_adapter=_video, gate_adapter=_gate)
        with tempfile.TemporaryDirectory() as td:
            rep = pipe.run("做一个15秒日漫深夜拉面馆识破谎言反转短片", out_dir=td, resolution="4k", dry_run=True, max_shot_retries=2)
            self.assertTrue(rep["overall_pass"])
            self.assertEqual(rep["upscale_passes_resolved"], 1)
            self.assertEqual(rep["surgical_retries"], [{"shot_id": "S02", "attempt": 1}])
            # Only S02 was retried — other shots rendered strictly once.
            self.assertEqual(sum(1 for sid, _ in calls if sid == "S02"), 2)
            self.assertTrue(all(sum(1 for s, _ in calls if s == sid) == 1 for sid, _ in calls if sid != "S02"))
            self.assertTrue(Path(rep["report_path"]).is_file())
            json.dumps(rep, ensure_ascii=False, allow_nan=False)

    def test_apache_only_routing_and_cli_flags(self) -> None:
        pipe = WishToVideoPipeline()
        with tempfile.TemporaryDirectory() as td:
            rep = pipe.run("Create a 15s dramatic twist short", out_dir=td, apache_only=True, dry_run=True, blocks=7)
            self.assertEqual(rep["video_backend"], APACHE_ONLY_VIDEO_BACKEND)
            for sp in rep["shot_plans"]:
                self.assertEqual(sp["backend_route"], APACHE_ONLY_VIDEO_BACKEND)
                self.assertEqual(sp["weight_license"], "Apache-2.0")

        ap = build_arg_parser()
        args = ap.parse_args(["--wish", "ramen twist", "--steps", "10", "--blocks", "8", "--render-e2e", "--dry-run"])
        self.assertEqual(args.steps, 10)
        self.assertEqual(args.blocks, 8)
        self.assertTrue(args.render_e2e)

    def test_plan_only_and_dry_run_never_load_llama_cpp(self) -> None:
        from unittest import mock
        from koma_h3.harness.anytime_director import AnytimeDirector

        with tempfile.TemporaryDirectory() as td:
            fake_gguf = Path(td) / "Qwen3.5-9B-Q4_K_M.gguf"
            fake_gguf.write_bytes(b"GGUF")
            with mock.patch("koma_h3.runtime.native_llm.discover_local_gguf_models", return_value=[fake_gguf]):
                director = AnytimeDirector()
                res_plan = director.direct("15s ramen twist", execution_mode="plan-only", dry_run=True, out_dir=td)
                self.assertNotIn("llama_cpp", sys.modules)
                self.assertEqual(res_plan.native_writer_kind, "deterministic_offline_creative")
                res_dry = director.direct("15s ramen twist", execution_mode="native", dry_run=True, offline_story=False, out_dir=td)
                self.assertNotIn("llama_cpp", sys.modules)
                self.assertEqual(res_dry.native_writer_kind, "deterministic_offline_creative")

    def test_run_story_room_unloads_owned_writer_in_finally(self) -> None:
        from unittest import mock
        from koma_h3.wish_brain._intent_parser_core import parse_wish
        from koma_h3.wish_brain._story_room_runner import run_story_room

        class _FakeOwnedWriter:
            writer_kind = "native_llama_cpp"
            gguf_path = Path("fake_qwen.gguf")
            def __init__(self, fail: bool = False) -> None:
                self.unloaded = 0
                self._fail = fail
            def draft_creative_treatment(self, wish_text: str, **kwargs) -> str:
                if self._fail:
                    raise RuntimeError("boom")
                return "【标题】拉面谜局\n【主题】反转\n【冲突】嘴硬\n【伏笔】碗\n【反转】早看穿了\n【台词】你先吃吧\n【台词】凉了可别怪谁"
            def unload(self) -> None:
                self.unloaded += 1

        spec = parse_wish("15秒深夜拉面馆识破谎言反转短片", block_count_override=4)
        w_ok = _FakeOwnedWriter(fail=False)
        with mock.patch("koma_h3.runtime.native_llm.NativeLocalCreativeWriter", return_value=w_ok):
            run_story_room(spec, offline_story=False)
        self.assertEqual(w_ok.unloaded, 1)

        w_err = _FakeOwnedWriter(fail=True)
        with mock.patch("koma_h3.runtime.native_llm.NativeLocalCreativeWriter", return_value=w_err):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                run_story_room(spec, offline_story=False)
        self.assertEqual(w_err.unloaded, 1)

    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys;"
            f"sys.path.insert(0, {str(REPO_ROOT)!r});"
            "import koma_h3.runtime.wish_pipeline, koma_h3.runtime.native_llm;"
            "banned = {'torch','scipy','cv2','PIL','onnxruntime','diffusers','transformers'};"
            "assert not [m for m in banned if m in sys.modules]; print('OK')"
        )
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
