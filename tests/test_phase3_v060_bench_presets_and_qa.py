# SPDX-License-Identifier: Apache-2.0
"""Phase 3 v0.6.0a0 verification: wish.py v3 default, koma-bench, presets, open-koma-qa, zero retired facades."""
from __future__ import annotations

import ast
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

from koma_h3.v3.design.capsule_recipe import VideoDesignCapsule
from koma_h3.v3.funnel import ModeAFunnelRunner, rehearse_shot_graph_pacing

_RETIRED_FACADES = (
    "koma_h3/_compat/metric_verifier.py",
    "koma_h3/audio_acting/scene_acoustic_mixer.py",
    "koma_h3/audio_acting/voice_designer.py",
    "koma_h3/contracts.py",
    "koma_h3/critic/critic_gates.py",
    "koma_h3/critic/lip_and_freshness_audit.py",
    "koma_h3/critic/motion_qa.py",
    "koma_h3/models/style_lora_recipe.py",
    "koma_h3/reverse/video_probe.py",
    "koma_h3/runtime/anime_cadence_engine.py",
    "koma_h3/runtime/anime_kuchipaku.py",
    "koma_h3/runtime/chain_bridge.py",
    "koma_h3/runtime/compositor_fx.py",
    "koma_h3/runtime/h3_graph.py",
    "koma_h3/runtime/multishot_consistency.py",
    "koma_h3/runtime/native_av_diffusion.py",
    "koma_h3/runtime/native_depth_parallax.py",
    "koma_h3/runtime/native_executors.py",
    "koma_h3/runtime/native_keyframe.py",
    "koma_h3/runtime/satsuei_compositor.py",
    "koma_h3/runtime/upscale_4k.py",
    "koma_h3/runtime/wan_graph.py",
    "koma_h3/wish_brain/anime_acting_grammar.py",
    "koma_h3/wish_brain/concept_divergent.py",
    "koma_h3/wish_brain/director_ir.py",
    "koma_h3/wish_brain/intent_parser.py",
    "koma_h3/wish_brain/motion_lexicon.py",
    "koma_h3/wish_brain/shot_director.py",
    "koma_h3/wish_brain/story_room.py",
    "koma_h3/wish_brain/world_state_ledger.py",
)

_PRESETS = (
    "presets/yofukashi_night_v1/preset.json",
    "presets/daily_comedy_cel_v1/preset.json",
    "presets/lofi_real_cel_v1/preset.json",
    "presets/beat_pop_mv_v1/preset.json",
    "presets/painterly_npr_one_take_v1/preset.json",
    "presets/sakuga_longhair_cel_v1/preset.json",
    "presets/anime_story_demo_v1/preset.json",
    "presets/nichijou_pastel_tv_cel_v1/preset.json",
    "presets/frieren_clean_sakuga_v1/preset.json",
)


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON token: {tok}")


def _run_py(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-X", "utf8", "-B", *args],
        cwd=str(REPO_ROOT),
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


class TestPhase3V060(unittest.TestCase):
    def test_wish_py_routes_v3_by_default_and_legacy_opt_in(self) -> None:
        proc = _run_py(
            str(REPO_ROOT / "scripts" / "wish.py"),
            "--wish",
            "做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片",
            "--backend",
            "wan22_apache",
            "--apache-only",
            "--dry-run",
            "--json",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        data = json.loads(proc.stdout, parse_constant=_reject_nonfinite)
        self.assertEqual(data["execution_path"], "v3")
        self.assertEqual(data["pipeline"], "v3")
        self.assertTrue(data["verified_pass"])
        self.assertTrue(data["apache_only"])
        self.assertEqual(data["backend_resolved"], "wan22_ti2v_5b")
        self.assertEqual(data["external_daemons_called"], 0)
        for bid in data["backends_used"]:
            self.assertFalse(bid.startswith("minimax_h3"), bid)

        # --apache-only blocks non-Apache community backend request fail-closed.
        blocked = _run_py(
            str(REPO_ROOT / "scripts" / "wish.py"),
            "--wish",
            "20s cel-shaded night short",
            "--backend",
            "minimax_h3",
            "--apache-only",
            "--dry-run",
            "--json",
        )
        self.assertNotEqual(blocked.returncode, 0)

        # --legacy opt-in routes cleanly to koma_h3.cli legacy pipeline.
        with tempfile.TemporaryDirectory(prefix="koma_wish_legacy_") as td:
            leg = _run_py(
                str(REPO_ROOT / "scripts" / "wish.py"),
                "--legacy",
                "--wish",
                "Create a 20s cel-shaded rooftop mystery short",
                "--backend",
                "wan22_apache",
                "--apache-only",
                "--dry-run",
                "--out-dir",
                td,
                "--json",
            )
            self.assertEqual(leg.returncode, 0, leg.stderr or leg.stdout)
            leg_data = json.loads(leg.stdout, parse_constant=_reject_nonfinite)
            self.assertEqual(leg_data["execution_mode"], "native_in_process")
            self.assertEqual(leg_data["backend"], "wan22_apache")
            self.assertTrue(leg_data["verified_pass"])

        # Explicit non-Apache backend in permitted region aligns backends_used with backend_resolved.
        h3_cn = _run_py(
            str(REPO_ROOT / "scripts" / "wish.py"),
            "--wish",
            "做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片",
            "--backend",
            "minimax_h3_prefix_stream",
            "--region",
            "CN",
            "--dry-run",
            "--json",
        )
        self.assertEqual(h3_cn.returncode, 0, h3_cn.stderr or h3_cn.stdout)
        h3_data = json.loads(h3_cn.stdout, parse_constant=_reject_nonfinite)
        self.assertEqual(h3_data["backend_resolved"], "minimax_h3_prefix_stream")
        self.assertIn("minimax_h3_prefix_stream", h3_data["backends_used"])
        self.assertNotIn("wan22_ti2v_5b", h3_data["backends_used"])

    def test_koma_bench_catches_all_48_defects_with_zero_false_rejects(self) -> None:
        proc = _run_py(str(REPO_ROOT / "scripts" / "run_koma_bench.py"), "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        rep = json.loads(proc.stdout, parse_constant=_reject_nonfinite)
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["caught"], 48)
        self.assertEqual(rep["total_defects"], 48)
        self.assertEqual(rep["clean_passed"], 48)
        self.assertEqual(rep["false_rejects"], 0)
        self.assertEqual(rep["awe"], 0.0)
        by_cls = {item["defect_class"]: item for item in rep["defect_results"]}
        self.assertEqual(by_cls["on_2s_vs_stutter"]["cadence_class"], "irregular_stutter_glitch")
        self.assertIn("hallucinated_shot_id", by_cls["critic_s07_hallucination"]["defects"])
        self.assertIn("S07", by_cls["critic_s07_hallucination"]["hallucinated_shot_ids"])
        self.assertIn("ai_slop_slogan_closer", by_cls["ai_slop_dialogue"]["defects"])
        self.assertIn("capsule_mean_v_out_of_band", by_cls["lofi_real_cel_overglow"]["defects"])
        self.assertIn("affine_slideshow_detected", by_cls["pillow_affine_slideshow"]["defects"])
        self.assertIn("stiff_mannequin_low_nonrigid_motion", by_cls["stiff_veo_mannequin"]["defects"])

    def test_dual_presets_load_via_capsule_and_pacing_rehearsal(self) -> None:
        sample = ModeAFunnelRunner().run(
            "做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片",
            profile="local-8gb",
            apache_only=True,
            dry_run=True,
            seed=7,
        )["graph"]
        for rel in _PRESETS:
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), rel)
            self.assertNotIn(b"\r", raw, rel)
            data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
            cap = VideoDesignCapsule.from_dict(data)
            self.assertTrue(cap.capsule_id)
            self.assertEqual(data["assets_bundled"], {"weights_bytes": 0, "copyrighted_frames": 0, "fonts_bytes": 0})
            self.assertEqual(data["comfyui_compiler_options"]["allowed_apache_prefixes"], ["wan22"])
            rehearsal = data["pacing_rehearsal"]
            paced = rehearse_shot_graph_pacing(
                sample,
                target_cps_max=float(rehearsal["target_cps_max"]),
                hard_cps_max=float(rehearsal["hard_cps_max"]),
                min_handle_s=float(rehearsal["min_handle_s"]),
                max_handle_s=float(rehearsal["max_handle_s"]),
            )
            self.assertEqual(paced["cost_usd"], 0.0)
            self.assertTrue(paced["passed"], f"{rel}: {paced}")
            vram = data["hardware_vram_tables"]
            self.assertEqual(vram["rtx_5060_sm120_8gb"]["ring3_sync"]["speedup_vs_naive"], 3.05)
            self.assertEqual(vram["rtx_5060_sm120_8gb"]["int8_convrot_fused"]["speedup_vs_fp16_dequant"], 2.83)
            self.assertEqual(vram["rtx_5060_sm120_8gb"]["liteca_bf16"]["history_cache_vram_delta_pct"], -93.73)
            self.assertEqual(vram["rtx_5060_sm120_8gb"]["bg_rife_char_hold"]["inner_char_unique_step_ratio"], 0.25)
            self.assertEqual(vram["colab_l4_22gb"]["vram_gb"], 22)

    def test_open_koma_qa_pass_and_fail_closed(self) -> None:
        qa_script = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        with tempfile.TemporaryDirectory(prefix="koma_qa_") as td:
            td_path = Path(td)
            res = ModeAFunnelRunner().run("做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片", apache_only=True, dry_run=True, seed=11)
            graph_p = td_path / "draft_graph_v3.json"
            graph_p.write_bytes((json.dumps(res["graph"], ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            cap_p = td_path / "capsule.json"
            cap_p.write_bytes((VideoDesignCapsule.from_dict(json.loads((REPO_ROOT / _PRESETS[0]).read_text(encoding="utf-8"))).to_json() + "\n").encode("utf-8"))

            ok = _run_py(
                qa_script,
                "--graph", str(graph_p),
                "--capsule", str(cap_p),
                "--preset", str(REPO_ROOT / _PRESETS[0]),
                "--apache-only",
                "--json",
            )
            self.assertEqual(ok.returncode, 0, ok.stderr or ok.stdout)
            ok_rep = json.loads(ok.stdout, parse_constant=_reject_nonfinite)
            self.assertTrue(ok_rep["passed"])

            # Fail closed on over-dense dialogue CPS graph.
            bad_cps = ModeAFunnelRunner().run("20s cel-shaded night short", apache_only=True, dry_run=True, seed=11)
            bad_graph_p = td_path / "bad_cps_graph.json"
            bad_graph_p.write_bytes((json.dumps(bad_cps["graph"], ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            cps_fail = _run_py(qa_script, "--graph", str(bad_graph_p), "--json")
            self.assertEqual(cps_fail.returncode, 1)

            # Fail closed on missing args.
            empty = _run_py(qa_script, "--json")
            self.assertEqual(empty.returncode, 1)

            # Fail closed on non-finite NaN JSON.
            bad_nan = td_path / "bad_preset.json"
            bad_nan.write_bytes(b'{"capsule_id":"x","hsv_sat_p90_max":NaN}\n')
            nan_proc = _run_py(qa_script, "--preset", str(bad_nan), "--json")
            self.assertEqual(nan_proc.returncode, 1)

            # Fail closed on PII home path leak (both backslash and forward-slash) and missing file.
            bad_pii = td_path / "bad_cap.json"
            pii_tok = "C:" + "\\\\" + "Users" + "\\\\" + "alice\\\\secret"
            bad_pii.write_bytes(('{"capsule_id":"' + pii_tok + '","display_name":"d","mood_axis":"m"}\n').encode("utf-8"))
            pii_proc = _run_py(qa_script, "--capsule", str(bad_pii), "--json")
            self.assertEqual(pii_proc.returncode, 1)
            bad_pii_fwd = td_path / "bad_cap_fwd.json"
            pii_fwd = "C:" + "/Users/" + "example/secret"
            bad_pii_fwd.write_bytes(('{"capsule_id":"' + pii_fwd + '","display_name":"d","mood_axis":"m"}\n').encode("utf-8"))
            pii_fwd_proc = _run_py(qa_script, "--capsule", str(bad_pii_fwd), "--json")
            self.assertEqual(pii_fwd_proc.returncode, 1)
            self.assertIn("pii_home_path_leak", json.loads(pii_fwd_proc.stdout)["checks"][0]["errors"])

            # Fail closed on non-numeric cost_usd, out-of-range CPS, non-wan22 default backend, and empty RTX VRAM table.
            base_preset = json.loads((REPO_ROOT / _PRESETS[0]).read_text(encoding="utf-8"))

            def _check_bad_preset(mutator: object, *extra_args: str) -> dict[str, object]:
                bad_p = json.loads(json.dumps(base_preset, allow_nan=False))
                mutator(bad_p)  # type: ignore[operator]
                fp = td_path / "mut_preset.json"
                fp.write_bytes((json.dumps(bad_p, allow_nan=False) + "\n").encode("utf-8"))
                pr = _run_py(qa_script, "--preset", str(fp), *extra_args, "--json")
                self.assertEqual(pr.returncode, 1, pr.stderr or pr.stdout)
                self.assertEqual(pr.stderr.strip(), "")
                return json.loads(pr.stdout, parse_constant=_reject_nonfinite)

            r_cost = _check_bad_preset(lambda d: d["pacing_rehearsal"].update({"cost_usd": "free"}))
            self.assertIn("preset_pacing_cost_usd_must_be_zero", r_cost["checks"][0]["errors"])  # type: ignore[index]
            r_cps = _check_bad_preset(lambda d: d["pacing_rehearsal"].update({"target_cps_max": 100.0, "hard_cps_max": 200.0}))
            self.assertIn("preset_target_cps_max_out_of_range", r_cps["checks"][0]["errors"])  # type: ignore[index]
            r_bk = _check_bad_preset(
                lambda d: d["comfyui_compiler_options"].update({"apache_only_default": False, "default_backend_apache": "minimax_h3_a3"}),
                "--apache-only",
            )
            self.assertIn("preset_default_backend_apache_must_be_wan22", r_bk["checks"][0]["errors"])  # type: ignore[index]
            r_vram = _check_bad_preset(lambda d: d["hardware_vram_tables"].update({"rtx_5060_sm120_8gb": {}}))
            self.assertIn("preset_missing_or_empty_rtx_5060_sm120_8gb_table", r_vram["checks"][0]["errors"])  # type: ignore[index]

            miss_proc = _run_py(qa_script, "--graph", str(td_path / "nope.json"), "--json")
            self.assertEqual(miss_proc.returncode, 1)

    def test_zero_retired_facades_and_zero_broken_imports(self) -> None:
        for rel in _RETIRED_FACADES:
            self.assertFalse((REPO_ROOT / rel).exists(), f"Retired facade still exists: {rel}")
        retired_mods = {rel[:-3].replace("/", ".") for rel in _RETIRED_FACADES}
        for folder in ("koma_h3", "scripts", "tests"):
            for fp in sorted((REPO_ROOT / folder).rglob("*.py")):
                tree = ast.parse(fp.read_text(encoding="utf-8"), fp.as_posix())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for a in node.names:
                            self.assertNotIn(a.name, retired_mods, f"{fp.as_posix()}:{node.lineno} imports {a.name}")
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        self.assertNotIn(node.module, retired_mods, f"{fp.as_posix()}:{node.lineno} imports {node.module}")
                        for a in node.names:
                            cand = f"{node.module}.{a.name}"
                            self.assertNotIn(cand, retired_mods, f"{fp.as_posix()}:{node.lineno} imports {cand}")

    def test_new_scripts_zero_top_level_heavy_imports(self) -> None:
        banned = {"torch", "cv2", "numpy", "scipy", "PIL", "onnxruntime", "diffusers", "transformers"}
        for rel in ("scripts/wish.py", "scripts/run_koma_bench.py", "scripts/open_koma_qa.py", "benchmarks/koma_bench/fixtures.py"):
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), rel)
            self.assertNotIn(b"\r", raw, rel)
            tree = ast.parse(raw.decode("utf-8"), rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], banned, rel)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned, rel)
            proc = _run_py(
                "-c",
                f"import sys, importlib; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                f"importlib.import_module({rel[:-3].replace('/', '.')!r}); "
                f"bad = sorted(m for m in {sorted(banned)!r} if m in sys.modules); "
                "assert not bad, bad",
            )
            self.assertEqual(proc.returncode, 0, f"{rel}: {proc.stderr or proc.stdout}")


if __name__ == "__main__":
    unittest.main()
