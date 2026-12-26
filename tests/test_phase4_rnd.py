# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for open-koma Phase 4 R&D deliverables."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from koma_h3.cli import collect_doctor_report
from koma_h3.v3.brain import (
    DramaArchitect,
    audit_bible_naturalness,
    audit_dialogue_naturalness,
    audit_script_text_naturalness,
    audit_subtext_dialogue_bible,
)
from koma_h3.v3.design import (
    LOFI_REAL_CEL_CAPSULE,
    VideoDesignCapsule,
    audit_episode_against_capsule,
    audit_lofi_real_cel_frame,
)
from koma_h3.v3.profiles import (
    SM120_8GB_VERIFIED_CONTRACTS,
    evaluate_local_8gb_preflight,
    resolve_runtime_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _strict_json(payload: object) -> str:
    txt = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    return txt


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


class TestPhase4DialogueNaturalness(unittest.TestCase):
    def test_clean_zh_and_en_dialogue_pass_with_cadence_and_cv(self) -> None:
        zh = (
            "林悠: 嘶，风真大。\n"
            "沈星: ……你也没拉拉链啊，站这儿吹半天了。\n"
            "林悠: 嗯？\n"
            "沈星: 诺，最后一杯热的，凉了就不好喝了嘛。"
        )
        rep_zh = audit_script_text_naturalness(zh)
        self.assertTrue(rep_zh["passed"], rep_zh)
        self.assertEqual(rep_zh["defects"], [])
        self.assertGreaterEqual(rep_zh["cadence_marker_count"], 4)
        self.assertGreaterEqual(rep_zh["turn_length_cv"], 0.18)
        _strict_json(rep_zh)

        en = [
            {"turn_id": "E1", "speaker_id": "a", "text": "Wait... did the train just leave?", "duration_s": 3.0},
            {"turn_id": "E2", "speaker_id": "b", "text": "Yeah.", "duration_s": 1.0},
            {"turn_id": "E3", "speaker_id": "a", "text": "Well, looks like we are stuck here for twenty minutes.", "duration_s": 4.0},
            {"turn_id": "E4", "speaker_id": "b", "text": "Uh, good thing I bought two teas.", "duration_s": 3.0},
        ]
        rep_en = audit_dialogue_naturalness(en)
        self.assertTrue(rep_en["passed"], rep_en)
        self.assertGreaterEqual(rep_en["cadence_marker_count"], 3)
        _strict_json(rep_en)

    def test_detects_all_zh_and_en_ai_slop_defects(self) -> None:
        bad_zh = [
            {"turn_id": "T1", "speaker_id": "a", "text": "正如你所知我们必须把这件事从头到尾一五一十交代得清清楚楚", "duration_s": 2.0},
            {"turn_id": "T2", "speaker_id": "b", "text": "在这个快节奏的时代，让我们一起感受生活的温暖。"},
            {"turn_id": "T3", "speaker_id": "a", "text": "这不仅仅是热饮，更是灵魂的共鸣。"},
            {"turn_id": "T4", "speaker_id": "b", "text": "这是星光，也是我们。"},
        ]
        r_zh = audit_dialogue_naturalness(bad_zh)
        self.assertFalse(r_zh["passed"])
        for code in (
            "ai_slop_slogan_closer",
            "stiff_exposition_dump",
            "robotic_parallel_symmetry",
            "breathless_run_on_line",
            "cps_exceeds_cap",
        ):
            self.assertIn(code, r_zh["defects"], r_zh)

        bad_en = [
            {"turn_id": "E1", "speaker_id": "a", "text": "In this fast-paced world, we have to delve into what makes this a testament to resilience."},
            {"turn_id": "E2", "speaker_id": "b", "text": "As you know I walked across the entire freezing platform without stopping once to check if the last express train was delayed again tonight."},
            {"turn_id": "E3", "speaker_id": "a", "text": "At the end of the day, remember that it is not just coffee.", "duration_s": 1.0},
            {"turn_id": "E4", "speaker_id": "b", "text": "We wait, we hope, we smile."},
        ]
        r_en = audit_dialogue_naturalness(bad_en)
        self.assertFalse(r_en["passed"])
        for code in ("ai_slop_slogan_closer", "stiff_exposition_dump", "breathless_run_on_line", "cps_exceeds_cap"):
            self.assertIn(code, r_en["defects"], r_en)

    def test_drama_architect_optional_naturalness_integration_and_invalid_inputs(self) -> None:
        bible, rep = DramaArchitect().draft_two_hander("雨夜便利店热饮斗嘴", seed=11)
        self.assertTrue(rep["passed"], rep)
        self.assertNotIn("naturalness_audit", rep)
        with_nat = audit_subtext_dialogue_bible(bible, include_naturalness=True)
        self.assertTrue(with_nat["passed"], with_nat)
        self.assertIn("naturalness_audit", with_nat)
        self.assertTrue(audit_bible_naturalness(bible)["passed"])

        # Uniform robotic parallel turns fail naturalness CV / repeated prefix checks.
        sym = [
            "今天天气真不错。",
            "今天心情真不错。",
            "今天茶水真不错。",
            "今天灯火真不错。",
        ]
        r_sym = audit_dialogue_naturalness(sym)
        self.assertFalse(r_sym["passed"])
        self.assertIn("robotic_parallel_symmetry", r_sym["defects"])
        codes = {hit["code"] for hit in r_sym["symmetry_hits"]}
        self.assertIn("repeated_turn_prefix", codes)
        self.assertIn("uniform_turn_length_cv", codes)

        for bad_inp in ("", "   ", [], {"wrong_key": []}, [{"text": "ok", "duration_s": 0.0}]):
            with self.assertRaises(ValueError):
                audit_dialogue_naturalness(bad_inp)

    def test_review_regressions_parallelism_colloquial_and_mixed_wps(self) -> None:
        # Blocker 1: intra-line ZH robotic parallelism caught (prefix + predicate triple)
        for line in ("你很棒，你很努力，你很温暖", "它既轻，它既稳，它既暖", "他很忙，我很累，你很烦"):
            rep = audit_dialogue_naturalness([line])
            self.assertFalse(rep["passed"], f"missed parallelism: {line}")
            self.assertIn("robotic_parallel_symmetry", rep["defects"])
        # Blocker 2: ordinary colloquial ZH lines must NOT false-reject
        for ok_line in ("那更是麻烦了。", "我不是生你气，而是太困了。", "嘶……好烫。……再晾两秒就回你。", "唔……被看见了？"):
            rep = audit_dialogue_naturalness([ok_line])
            self.assertTrue(rep["passed"], f"false reject on {ok_line}: {rep}")
        # Explicit AI-slop templates still caught
        for slop_line in ("这不仅仅是咖啡，更是态度。", "不只是工具，更是生活美学。", "不仅是助手，更是一种陪伴。"):
            rep = audit_dialogue_naturalness([slop_line])
            self.assertFalse(rep["passed"], f"missed slop: {slop_line}")
            self.assertIn("ai_slop_slogan_closer", rep["defects"])
        # Nit 6: mixed CJK+EN turn checks EN wps independently (cps=5.0 OK, wps=4.0 > 3.5 FAIL)
        mixed = [{"turn_id": "M1", "speaker_id": "a", "text": "嗯，run away right now", "duration_s": 1.0}]
        r_mix = audit_dialogue_naturalness(mixed)
        self.assertFalse(r_mix["passed"], r_mix)
        self.assertIn("cps_exceeds_cap", r_mix["defects"])
        self.assertEqual([v["metric"] for v in r_mix["cps_violations"]], ["wps"])

    def test_open_koma_qa_dialogue_cli_pass_and_fail(self) -> None:
        qa_script = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        with tempfile.TemporaryDirectory() as tmp:
            good_p = Path(tmp) / "good.txt"
            bad_p = Path(tmp) / "bad.json"
            good_p.write_bytes("甲: 嘶，好冷。\n乙: ……给你，刚捂热的。\n甲: 嗯，谢了嘛。\n".encode("utf-8"))
            bad_p.write_bytes(
                json.dumps(
                    {"lines": ["在这个快节奏的时代，让我们一起感受生活的温暖。"]},
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            )
            p_ok = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", qa_script, "--dialogue", str(good_p), "--json"],
                cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr or p_ok.stdout)
            self.assertTrue(json.loads(p_ok.stdout)["passed"])

            p_bad = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", qa_script, "--dialogue", str(bad_p), "--json"],
                cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(p_bad.returncode, 1, p_bad.stdout)
            bad_rep = json.loads(p_bad.stdout)
            self.assertFalse(bad_rep["passed"])
            self.assertIn("dialogue:ai_slop_slogan_closer", bad_rep["checks"][0]["errors"])


class TestPhase4LofiRealCelPreset(unittest.TestCase):
    def test_preset_json_roundtrip_and_all_three_qa_presets(self) -> None:
        preset_path = REPO_ROOT / "presets" / "lofi_real_cel_v1" / "preset.json"
        raw = preset_path.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        data = json.loads(raw.decode("utf-8"))
        cap = VideoDesignCapsule.from_dict(data)
        self.assertEqual(cap.capsule_id, "lofi_real_cel_v1")
        self.assertEqual(cap.mean_v_band, (0.26, 0.44))
        self.assertEqual(cap.mean_s_max, 0.32)
        self.assertEqual(cap.hsv_sat_p90_max, 0.64)
        self.assertEqual(cap.shadow_p10_v_min, 0.05)
        self.assertEqual(cap.pure_black_lineart_ratio_max, 0.03)
        self.assertEqual(cap.max_pink_backlit_to_lit_ratio, 0.18)
        self.assertTrue(cap.foreground_occluder_required)
        self.assertTrue(cap.diegetic_ambient_only)
        self.assertEqual(VideoDesignCapsule.from_json(LOFI_REAL_CEL_CAPSULE.to_json()), LOFI_REAL_CEL_CAPSULE)

        qa_script = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        for rel in (
            "presets/yofukashi_night_v1/preset.json",
            "presets/daily_comedy_cel_v1/preset.json",
            "presets/lofi_real_cel_v1/preset.json",
        ):
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", qa_script, "--preset", str(REPO_ROOT / rel), "--apache-only", "--json"],
                cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{rel}: {proc.stderr or proc.stdout}")
            self.assertTrue(json.loads(proc.stdout)["passed"])

    def test_lofi_capsule_and_frame_audit_edges(self) -> None:
        import numpy as np

        bad_metrics = {
            "mean_v": 0.62,
            "mean_s": 0.45,
            "hsv_sat_p90": 0.80,
            "shadow_p10_v": 0.01,
            "pure_black_lineart_ratio": 0.08,
            "pink_backlit_to_lit_ratio": 0.42,
            "has_foreground_occluder": False,
            "diegetic_ambient_only": False,
        }
        rep = audit_episode_against_capsule(LOFI_REAL_CEL_CAPSULE, bad_metrics)
        self.assertFalse(rep["passed"])
        for d in (
            "capsule_mean_v_out_of_band",
            "capsule_mean_s_exceeded",
            "capsule_sat_p90_exceeded",
            "capsule_shadow_p10_crushed",
            "capsule_pure_black_lineart_exceeded",
            "capsule_pink_backlit_rim_exceeded",
            "capsule_missing_foreground_occluder",
            "capsule_non_diegetic_glow_detected",
        ):
            self.assertIn(d, rep["defects"])

        # Crushed pure-black frame fails shadow_p10_v and pure_black_lineart_ratio.
        black = np.zeros((32, 32, 3), dtype=np.uint8)
        b_res = audit_lofi_real_cel_frame(black, has_foreground_occluder=True, diegetic_ambient_only=True)
        self.assertFalse(b_res["passed"])
        self.assertIn("capsule_shadow_p10_crushed", b_res["defects"])
        self.assertIn("capsule_pure_black_lineart_exceeded", b_res["defects"])

        # Clean matte low-key plate passes.
        clean = np.full((64, 64, 3), [0.24, 0.27, 0.34], dtype=np.float32)
        clean[:, :10] = [0.12, 0.13, 0.16]
        clean[12:54, 22:46] = [0.30, 0.28, 0.31]
        clean[12:54, 44:47] = [0.43, 0.39, 0.33]
        c_res = audit_lofi_real_cel_frame(clean, has_foreground_occluder=True, diegetic_ambient_only=True)
        self.assertTrue(c_res["passed"], c_res)

        # Nit 3: nested-only dict with canonical or alias key must not fall back to 0.035
        nested_canon = {"capsule_id": "n1", "display_name": "N1", "mood_axis": "m", "lofi_real_cel_craft": {"pure_black_lineart_ratio_max": 0.02}}
        nested_alias = {"capsule_id": "n2", "display_name": "N2", "mood_axis": "m", "lofi_real_cel_craft": {"pure_black_lineart_max": 0.015}}
        self.assertEqual(VideoDesignCapsule.from_dict(nested_canon).pure_black_lineart_ratio_max, 0.02)
        self.assertEqual(VideoDesignCapsule.from_dict(nested_alias).pure_black_lineart_ratio_max, 0.015)

        # Nit 7: backlit_to_lit_rim_max == 0.0 handled cleanly without ValueError
        zero_rim_cap = VideoDesignCapsule(
            capsule_id="zero_rim", display_name="Zero Rim", mood_axis="m",
            backlit_to_lit_rim_max=0.0, pure_black_lineart_ratio_max=0.03,
            mean_v_band=(0.26, 0.44), mean_s_max=0.32, shadow_p10_v_min=0.05,
        )
        z_ok = audit_lofi_real_cel_frame(clean, has_foreground_occluder=True, diegetic_ambient_only=True, capsule=zero_rim_cap)
        self.assertTrue(z_ok["passed"], z_ok)
        bilat = clean.copy()
        bilat[12:54, 19:22] = [0.95, 0.15, 0.80]
        bilat[12:54, 46:49] = [0.95, 0.15, 0.80]
        z_bad = audit_lofi_real_cel_frame(bilat, has_foreground_occluder=True, diegetic_ambient_only=True, capsule=zero_rim_cap)
        self.assertFalse(z_bad["passed"], z_bad)
        self.assertIn("symmetric_wrap_rim_exceeds_directional_ratio", z_bad["defects"])


class TestPhase4Sm120ProfilesAndDoctor(unittest.TestCase):
    def test_verified_contracts_and_preflight_guard(self) -> None:
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["ring3_sync"]["speedup_vs_naive"], 3.05)
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["ring3_sync"]["peak_wddm_rss_gib"], 12.26)
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["ring3_sync"]["full_pin_rss_gib"], 19.27)
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["ring3_sync"]["rss_delta_pct"], -36.4)
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["liteca_k3_h3_bf16"]["compressed_mib"], 541.5)
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["liteca_k3_h3_bf16"]["baseline_mib"], 8640.0)
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["int8_convrot_fused"]["peak_vram_alloc_mib"], 2471.86)
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["int8_convrot_fused"]["ms_per_frame"], 82.27)
        self.assertEqual(SM120_8GB_VERIFIED_CONTRACTS["bg_rife_char_hold"]["cadence_rule"], "on-2s")

        ok = evaluate_local_8gb_preflight(used_mib=512.0)
        self.assertTrue(ok["passed"], ok)
        self.assertEqual(ok["vram_guard_status"], "clear")
        _strict_json(ok)

        unmeasured = evaluate_local_8gb_preflight(used_mib=None)
        self.assertTrue(unmeasured["passed"])
        self.assertEqual(unmeasured["vram_guard_status"], "unmeasured")

        bad = evaluate_local_8gb_preflight(
            used_mib=5120.0,
            liteca_dtype="fp32",
            char_interp_mode="naive_rife",
            ring3_sync_enabled=False,
            int8_convrot_vae=False,
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["vram_guard_status"], "occupied_over_budget")
        for d in (
            "resident_vram_exceeds_budget",
            "liteca_fp32_bank_forbidden",
            "naive_rife_on_cel_characters_forbidden",
        ):
            self.assertIn(d, bad["defects"])

        for bad_mib in (-1.0, float("nan"), float("inf"), True, "100"):
            with self.assertRaises(ValueError):
                evaluate_local_8gb_preflight(used_mib=bad_mib)  # type: ignore[arg-type]

        prof = resolve_runtime_profile("local-8gb")
        self.assertIn("sm120_8gb_contracts", prof)
        _strict_json(prof)

    def test_doctor_exposes_local_8gb_preflight_without_heavy_imports(self) -> None:
        fake_gpu = {
            "nvidia_smi_found": True,
            "cuda_visible_devices_disabled": True,
            "gpus": [{"name": "RTX 5060", "memory_total_mib": 8151.0, "memory_free_mib": 3000.0, "driver_version": "570"}],
        }
        with mock.patch("koma_h3.cli._check_gpu", return_value=fake_gpu):
            doc = collect_doctor_report()
        self.assertIn("local_8gb_preflight", doc)
        pf = doc["local_8gb_preflight"]
        self.assertFalse(pf["passed"])
        self.assertEqual(pf["used_mib"], 5151.0)
        self.assertIn("resident_vram_exceeds_budget", pf["defects"])
        self.assertFalse(doc["torch_loaded"])

        # Nit 5: bool values in gpu memory fields must be treated as unmeasured, not 0/1 MiB
        bool_gpu = {"gpus": [{"name": "RTX 5060", "memory_total_mib": True, "memory_free_mib": False}]}
        with mock.patch("koma_h3.cli._check_gpu", return_value=bool_gpu):
            bdoc = collect_doctor_report()
        self.assertIsNone(bdoc["local_8gb_preflight"]["used_mib"])
        self.assertEqual(bdoc["local_8gb_preflight"]["vram_guard_status"], "unmeasured")

    def test_zero_top_level_heavy_imports_in_phase4_modules(self) -> None:
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.v3.brain.dialogue_naturalness; "
            "import koma_h3.v3.design.capsule_recipe; "
            "import koma_h3.v3.design.lighting_and_cel; "
            "import koma_h3.v3.profiles; "
            "import benchmarks.koma_bench.fixtures; "
            "banned = ('torch', 'cv2', 'PIL', 'transformers', 'diffusers', 'numpy'); "
            "leaked = [m for m in banned if m in sys.modules]; "
            "assert not leaked, f'leaked={leaked}'; "
            "print('CLEAN_PHASE4_IMPORTS')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("CLEAN_PHASE4_IMPORTS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
