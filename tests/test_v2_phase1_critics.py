"""Phase 1 v2.0 tests: fail-closed critics, single thresholds, evidence, G6 & flywheel."""

from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import koma_h3.critic._mv as mv_facade
import koma_h3.critic as critic_pkg
import koma_h3.critic.gate_runner as cg_facade
from koma_h3.critic.defect_evidence import (
    DefectEvidence,
    GauntletIsolationContract,
    build_draft_blind_rubric,
    verify_gauntlet_isolation,
)
from koma_h3.critic.eval_flywheel import (
    evaluate_judge_promotion_guard,
    gate_judge_by_defect_type,
)
from koma_h3.critic import alignment_audit as aa_mod
from koma_h3.critic import freshness_audit as lf_facade
from koma_h3.critic import temporal_audit as mq_facade
from koma_h3.critic import voice_eval_plugins as ve_mod
from koma_h3.critic.story_critic import evaluate_story_and_directing, run_autonomous_story_loop
from koma_h3.critic.thresholds import (
    CANONICAL_HF_BOIL_MAX_RATIO,
    CANONICAL_MAX_CLIP_RATIO,
    CANONICAL_MIN_F0_PITCH_IQR_ST,
    CANONICAL_MIN_MOTION_TEXTURE_FLOOR,
    CANONICAL_TRUE_PEAK_CEILING_DBTP,
    DEFAULT_GATE_THRESHOLDS,
)
from koma_h3.critic.verifier_fuzzer import run_critic_fuzz_gate
from koma_h3.critic.verifier_fuzzer_fixtures import _make_base_benign_metrics, _make_local_motion_clip
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots
from koma_h3.wish_brain._shot_director_types import FLAT_2D_UNSAFE_MOVES
from koma_h3.wish_brain._story_room_runner import run_story_room

_HEAVY_MODS = ("torch", "scipy", "cv2", "PIL", "onnxruntime", "diffusers", "transformers")


def _write_png(path: Path, rgb_u8: np.ndarray) -> str:
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    path.write_bytes(png)
    return hashlib.sha256(png).hexdigest()


class TestCanonicalThresholdsAndHygiene(unittest.TestCase):
    def test_single_canonical_constants_wired(self) -> None:
        self.assertEqual(CANONICAL_MIN_F0_PITCH_IQR_ST, 1.1)
        self.assertEqual(CANONICAL_MAX_CLIP_RATIO, 0.0)
        self.assertEqual(CANONICAL_TRUE_PEAK_CEILING_DBTP, -1.0)
        self.assertGreater(CANONICAL_MIN_MOTION_TEXTURE_FLOOR, 0.0)
        self.assertGreater(CANONICAL_HF_BOIL_MAX_RATIO, 0.0)
        self.assertEqual(DEFAULT_GATE_THRESHOLDS["min_f0_pitch_iqr_st"], 1.1)
        self.assertEqual(DEFAULT_GATE_THRESHOLDS["max_clip_ratio"], 0.0)
        self.assertEqual(DEFAULT_GATE_THRESHOLDS["max_peak_dbfs"], -1.0)
        self.assertTrue(DEFAULT_GATE_THRESHOLDS["enforce_frame_eff_dps"])

    def test_loc_caps_encoding_and_zero_critic_except_pass(self) -> None:
        critic_dir = REPO_ROOT / "koma_h3" / "critic"
        facades = {"critic_gates.py", "motion_qa.py", "lip_and_freshness_audit.py"}
        for path in sorted(critic_dir.rglob("*.py")):
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {path}")
            self.assertNotIn(b"\r", raw, f"CRLF in {path}")
            text = raw.decode("utf-8")
            loc = len(text.splitlines())
            cap = 250 if path.name in facades else 500
            self.assertLessEqual(loc, cap, f"{path.name} has {loc} LOC > {cap}")
            tree = ast.parse(text, filename=path.name)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], _HEAVY_MODS, f"{path}: {a.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], _HEAVY_MODS, f"{path}: {node.module}")
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and len(node.body) == 1:
                    if isinstance(node.body[0], ast.Pass):
                        self.assertNotIsInstance(node.type, ast.Name, f"Silent except pass in {path}:{node.lineno}")
                    if isinstance(node.type, ast.Name) and node.type.id == "FileNotFoundError":
                        self.fail(f"FileNotFoundError handler in {path}:{node.lineno}")

        mv_path = REPO_ROOT / "koma_h3" / "critic" / "_mv" / "__init__.py"
        mv_loc = len(mv_path.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(mv_loc, 250)

    def test_clean_subprocess_import_and_facades(self) -> None:
        code = (
            "import sys;"
            f"sys.path.insert(0, {str(REPO_ROOT)!r});"
            "import koma_h3.critic, koma_h3.critic.gate_runner, koma_h3.critic.temporal_audit, "
            "koma_h3.critic.freshness_audit, koma_h3.critic._mv, "
            "koma_h3.critic.defect_evidence, koma_h3.critic.story_critic, koma_h3.critic.eval_flywheel;"
            f"bad = [m for m in {_HEAVY_MODS!r} if m in sys.modules];"
            "assert not bad, bad"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        for mod in (cg_facade, mq_facade, lf_facade, mv_facade, critic_pkg):
            for name in mod.__all__:
                self.assertTrue(hasattr(mod, name), f"{mod.__name__} missing {name}")


class TestFailClosedGatesAndTemporalAudits(unittest.TestCase):
    def test_four_state_fail_closed_not_run_and_pass(self) -> None:
        empty = cg_facade.evaluate_block_gates({}, block_id="empty_blk")
        self.assertEqual(empty["overall_status"], "NOT_RUN")
        self.assertEqual(empty["verdict"], "NOT_RUN")
        self.assertFalse(empty["overall_pass"])
        self.assertEqual(len(empty["not_run_gates"]), 5)
        self.assertTrue(empty["missing_required_metrics"])

        partial = cg_facade.evaluate_block_gates({"eff_dps": 11.5}, block_id="partial_blk")
        self.assertEqual(partial["overall_status"], "NOT_RUN")
        self.assertFalse(partial["overall_pass"])
        self.assertEqual(partial["gates"]["G2_visual_physics"]["status"], "PASS")
        self.assertEqual(partial["gates"]["G1_identity"]["status"], "NOT_RUN")

        full = cg_facade.evaluate_block_gates(_make_base_benign_metrics(block_id="ok_blk"))
        self.assertEqual(full["overall_status"], "PASS")
        self.assertTrue(full["overall_pass"])

        strict_unk = cg_facade.evaluate_gate_status_strict(
            {"G1_identity": True, "G2_visual_physics": "mystery", "G3_audio_acting": True, "G4_continuity": True, "G5_taste_intent": True}
        )
        self.assertEqual(strict_unk["overall_status"], "UNKNOWN")
        self.assertFalse(strict_unk["overall_pass"])
        json.dumps(empty, allow_nan=False)

    def test_enforce_frame_eff_dps_and_anime_tome_exemption(self) -> None:
        # Static clip outside planned_hold_windows fails BOTH inactivity shortcut & eff_dps!
        static = np.full((12, 48, 64, 3), 0.45, dtype=np.float32)
        metrics = _make_base_benign_metrics(block_id="static_no_hold")
        metrics.pop("eff_dps")
        fail_res = cg_facade.evaluate_block_gates(metrics, pre_satsuei_frames_thwc=static)
        self.assertEqual(fail_res["frame_source"], "pre_satsuei_raw")
        self.assertEqual(fail_res["overall_status"], "FAIL")
        self.assertTrue(fail_res["enforce_frame_eff_dps"])
        subcodes = {d["subcode"] for d in fail_res["defects"]}
        self.assertIn("inactivity_shortcut_static_clip", subcodes)
        self.assertIn("eff_dps_dead_slideshow", subcodes)

        # Same static clip inside Anime Tome planned_hold_windows (0.0s .. 0.6s @ 24fps) is exempt!
        exempt_res = cg_facade.evaluate_block_gates(
            metrics,
            pre_satsuei_frames_thwc=static,
            planned_hold_windows=[(0.0, 0.6)],
        )
        self.assertTrue(exempt_res["planned_hold_exempt"])
        self.assertEqual(exempt_res["inactivity_report"]["verdict"], "PASS")
        self.assertEqual(exempt_res["overall_status"], "PASS", exempt_res["defects"])

    def test_hf_boil_detector_vs_clean_cel_motion(self) -> None:
        clean = _make_local_motion_clip(t=9, on_twos=True)
        clean_res = mq_facade.audit_hf_flicker_boil(clean)
        self.assertTrue(clean_res["passed"], clean_res)

        rng = np.random.default_rng(13)
        boil = np.empty((9, 48, 64, 3), dtype=np.float32)
        base = rng.uniform(0.35, 0.65, size=(48, 64, 3)).astype(np.float32)
        for t in range(9):
            delta = 0.25 if (t % 2 == 0) else -0.25
            boil[t] = np.clip(base + delta, 0.0, 1.0)
        boil_res = mq_facade.audit_hf_flicker_boil(boil)
        self.assertFalse(boil_res["passed"], boil_res)
        self.assertEqual(boil_res["subcode"], "hf_flicker_boil_detected")

    def test_wave_kl_auditors_actually_invoked_in_gate_runner(self) -> None:
        # Build frozen head with flapping mouth ROI (fails lip stiffness + talking activity if silent/flat).
        frames = np.full((12, 64, 64, 3), 0.5, dtype=np.float32)
        frames[:, 12:52, 16:48, :] = (0.85, 0.72, 0.64)
        for t in range(12):
            if t % 2 == 1:
                frames[t, 38:46, 26:38, :] = (0.20, 0.05, 0.08)
        audio = np.zeros(12 * 2000, dtype=np.float32)  # 48kHz @ 24fps silent audio -> silent mouth twitch!
        shot_a = np.full((48, 48, 3), (40, 80, 180), dtype=np.uint8)
        shot_b = np.full((48, 48, 3), (200, 40, 50), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            p1, p2 = Path(td) / "s1.png", Path(td) / "s2.png"
            sha1 = _write_png(p1, shot_a)
            _write_png(p2, shot_b)
            m = _make_base_benign_metrics(
                block_id="kl_invoked",
                mouth_roi=[24, 36, 40, 48],
                audio_samples=audio,
                audio_sr=48000,
                shot_frames_or_paths=[p1, p2],
                forbidden_asset_sha256s=[sha1],
                shot_prompts=["same camera move", "same camera move"],
            )
            res = cg_facade.evaluate_block_gates(m, pre_satsuei_frames_thwc=frames)
        self.assertEqual(res["overall_status"], "FAIL")
        self.assertEqual(
            set(res["wave_kl_reports"].keys()),
            {"talking_lip_activity", "face_stiffness", "cross_shot_style", "character_env_coherence", "distinct_shot_prompts"},
        )
        subcodes = {d["subcode"] for d in res["defects"]}
        self.assertIn("silent_mouth_twitch", subcodes)
        self.assertIn("stiff_sticker_mouth_detected", subcodes)
        self.assertIn("recycled_demo_asset_detected", subcodes)
        self.assertIn("reused_identical_motion_prompt", subcodes)

    def test_text_clutter_stroke_cc_proxy_avoids_rain_and_foliage_fp(self) -> None:
        flat = np.full((64, 64, 3), 128, dtype=np.uint8)
        self.assertTrue(aa_mod.check_pixel_frame_text_clutter(flat)["passed"])

        # Sparse diagonal rain streaks -> PASS (no false positive!)
        rain = np.full((64, 64, 3), 40, dtype=np.uint8)
        for k in range(0, 64, 16):
            for r in range(64):
                rain[r, (k + r // 2) % 64] = (200, 210, 230)
        self.assertTrue(aa_mod.check_pixel_frame_text_clutter(rain)["passed"])

        # Organic irregular foliage blobs -> PASS (high stroke-width CV!)
        rng = np.random.default_rng(7)
        foliage = np.full((64, 64, 3), (42, 78, 38), dtype=np.uint8)
        for _ in range(18):
            y0, x0 = int(rng.integers(0, 50)), int(rng.integers(0, 48))
            h_b, w_b = int(rng.integers(3, 14)), int(rng.integers(2, 18))
            foliage[y0 : y0 + h_b, x0 : x0 + w_b] = (int(rng.integers(70, 145)), int(rng.integers(110, 195)), 55)
        self.assertTrue(aa_mod.check_pixel_frame_text_clutter(foliage)["passed"])

        # Dense uniform-stroke glyph band -> FAIL
        text_band = flat.copy()
        text_band[52:, ::2, :] = 0
        text_band[52:, 1::2, :] = 255
        bad = aa_mod.check_pixel_frame_text_clutter(text_band)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["method"], "stroke_width_cc_proxy")

    def test_fuzz_gate_still_awe_zero(self) -> None:
        fuzz = run_critic_fuzz_gate()
        self.assertEqual(fuzz["awe"], 0.0)
        self.assertEqual(fuzz["false_rejects"], 0)
        self.assertTrue(fuzz["all_passed"])


class TestDefectEvidenceGauntletStoryAndFlywheel(unittest.TestCase):
    def test_defect_evidence_and_gauntlet_isolation(self) -> None:
        ev = DefectEvidence(
            defect_code="lighting_pop_discontinuity",
            severity="high",
            frame_range=(12, 18),
            bbox_norm=(0.2, 0.1, 0.7, 0.8),
            block_id="b02",
        )
        trace = ev.to_defect_trace()
        self.assertEqual(trace.metadata["frame_range"], [12, 18])
        self.assertEqual(trace.metadata["bbox_norm"], [0.2, 0.1, 0.7, 0.8])
        with self.assertRaises(ValueError):
            DefectEvidence("local_visual_defect", "high", (5, 2), (0.1, 0.1, 0.5, 0.5))
        with self.assertRaises(ValueError):
            DefectEvidence("local_visual_defect", "high", (0, 2), (0.6, 0.1, 0.5, 0.5))

        rubric = build_draft_blind_rubric({"sharpness": "crisp_cel_ink"}, rubric_id="r1", round_index=1)
        ok_contract = GauntletIsolationContract(
            author_id="author_a", critic_id="critic_b", critic_session_id="sess_01", rubric_hash=rubric["rubric_hash"],
        )
        self.assertTrue(verify_gauntlet_isolation(ok_contract, rubric)["isolated"])
        self_grade = replace(ok_contract, critic_id="author_a")
        self.assertIn("author_critic_self_grading_forbidden", verify_gauntlet_isolation(self_grade, rubric)["violations"])
        reused = verify_gauntlet_isolation(ok_contract, rubric, prior_critic_session_ids=["sess_01"])
        self.assertIn("reused_critic_session_id", reused["violations"])
        tampered = {**rubric, "criteria": {"sharpness": "lowered_bar"}}
        self.assertIn("registered_rubric_hash_tampered", verify_gauntlet_isolation(ok_contract, tampered)["violations"])
        with self.assertRaises(ValueError):
            build_draft_blind_rubric({"draft_preview": "leak.mp4"}, rubric_id="bad")

    def test_story_critic_vb18_fixes(self) -> None:
        spec = parse_wish("黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画")
        script = run_story_room(spec)
        shots = plan_directorial_shots(spec, script, is_flat_2d_style=True)

        # 1. FileNotFoundError MUST propagate loudly (no silent swallow).
        with mock.patch("koma_h3.critic.story_critic.lint_text_segment", side_effect=FileNotFoundError("rules missing")):
            with self.assertRaises(FileNotFoundError):
                evaluate_story_and_directing(spec, script, shots)

        # 2. Single 2-char CJK substring must NOT pass wish_fidelity.
        fake_script = replace(
            script,
            title="山庙青瓦",
            logline="青瓦静静。",
            theme_thesis="静默。",
            active_props=("茶盏",),
            beats=tuple(replace(b, summary="青瓦黄鼠。", visual_action="端茶", setting_anchor="院落") for b in script.beats),
            dialogue_turns=tuple(replace(d, surface_text="坐吧。", subtext="留客。") for d in script.dialogue_turns),
        )
        neutral_shots = tuple(
            replace(
                sh,
                staging=replace(sh.staging, foreground_occluder="门框", midground_action="端茶", background_story_payoff="院落"),
            )
            for sh in shots
        )
        weak_spec = parse_wish("黄鼠狼讨封")
        with mock.patch("koma_h3.critic.story_critic.extract_wish_anchors", return_value=["黄鼠狼"]):
            weak_res = evaluate_story_and_directing(weak_spec, fake_script, neutral_shots)
        self.assertFalse(weak_res["sub_gates"]["wish_fidelity"]["passed"])

        # 3. axis_180_flip, soundscape_speech_leak, lighting_color_script_mismatch gate passed & score!
        flipped = list(shots)
        flipped[0] = replace(flipped[0], shot_scale="MCU", eyeline_axis="left_to_right_180")
        flipped[1] = replace(flipped[1], shot_scale="CU", eyeline_axis="right_to_left_180")
        flipped[0] = replace(flipped[0], color_script=replace(flipped[0].color_script, key_temp_k=3200))
        cool_beats = list(script.beats)
        cool_beats[0] = replace(cool_beats[0], summary="冷青冰蓝室内灯光。")
        poison_script = replace(script, beats=tuple(cool_beats))
        poison_res = evaluate_story_and_directing(
            spec,
            poison_script,
            tuple(flipped),
            compiled_blocks=[{"prompt_sections": {"overall_soundscape": "target voice level -19 dBFS gasp"}}],
        )
        self.assertFalse(poison_res["passed"])
        self.assertLess(poison_res["score_0_100"], 100.0)
        for code in ("axis_180_flip", "soundscape_speech_leak", "lighting_color_script_mismatch"):
            self.assertIn(code, poison_res["defect_codes"])

        # 4. run_autonomous_story_loop passes is_flat_2d_style and blocks unsafe flat-2D moves.
        _, loop_shots, loop_rep = run_autonomous_story_loop(spec, offline_only=True, is_flat_2d_style=True)
        self.assertTrue(loop_rep["is_flat_2d_style"])
        for sh in loop_shots:
            self.assertNotIn(sh.camera_move_slug, FLAT_2D_UNSAFE_MOVES)

    def test_flywheel_advisory_only_promotion_guard_and_cosine_advisory(self) -> None:
        # Synthetic high-kappa perfect scores MUST stay advisory_only!
        synth = (
            [{"defect_type": "lip_drift", "human_pass": False, "judge_pass": False, "label_source": "synthetic"}] * 40
            + [{"defect_type": "lip_drift", "human_pass": True, "judge_pass": True, "label_source": "synthetic"}] * 60
        )
        g_syn = gate_judge_by_defect_type(synth)
        self.assertEqual(g_syn["blocked_types"], ["lip_drift"])
        self.assertTrue(g_syn["defect_types"]["lip_drift"]["advisory_only"])
        p_syn = evaluate_judge_promotion_guard(synth)
        self.assertFalse(p_syn["can_promote"])
        self.assertEqual(p_syn["promotion_status"], "advisory_only")

        # Missing explicit label_source blocked by promotion guard!
        missing_src = (
            [{"defect_type": "lip_drift", "human_pass": False, "judge_pass": False}] * 40
            + [{"defect_type": "lip_drift", "human_pass": True, "judge_pass": True}] * 60
        )
        p_miss = evaluate_judge_promotion_guard(missing_src)
        self.assertFalse(p_miss["can_promote"])
        self.assertIn("missing_verified_human_label_source", p_miss["defect_types"]["lip_drift"]["block_reasons"])

        # Real human-labeled dataset with ci95_low >= 0.70, n_fail >= 15, FRR <= 0.15 promotes cleanly!
        real_ok = (
            [{"defect_type": "lip_drift", "human_pass": False, "judge_pass": False, "label_source": "human_real"}] * 36
            + [{"defect_type": "lip_drift", "human_pass": False, "judge_pass": True, "label_source": "human_real"}] * 4
            + [{"defect_type": "lip_drift", "human_pass": True, "judge_pass": True, "label_source": "human_real"}] * 56
            + [{"defect_type": "lip_drift", "human_pass": True, "judge_pass": False, "label_source": "human_real"}] * 4
        )
        p_ok = evaluate_judge_promotion_guard(real_ok)
        self.assertTrue(p_ok["can_promote"])
        self.assertEqual(p_ok["promotion_status"], "enforcing")

        # Speaker cosine advisory rule (@GoSailGlobal): NEVER hard reject!
        cos_adv = ve_mod.evaluate_speaker_cosine_advisory(0.50)
        self.assertTrue(cos_adv["advisory_only"])
        self.assertFalse(cos_adv["can_hard_reject"])
        self.assertEqual(cos_adv["verdict"], "ADVISORY_WARN")


if __name__ == "__main__":
    unittest.main()
