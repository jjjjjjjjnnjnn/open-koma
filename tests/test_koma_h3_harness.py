"""Offline CPU unit & adversarial fuzz tests for KOMA-H3 harness and critic."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.critic import estimate_eff_dps_from_frames, evaluate_block_gates, run_critic_fuzz_gate
from koma_h3.harness import (
    AuditedStoppingGate,
    DEFECT_TO_REPAIR_ACTION,
    DefectTrace,
    DualThresholdConformalPruner,
    EngramCorruptionError,
    EngramVault,
    EvalContaminationError,
    FORBIDDEN_REPAIR_ACTIONS,
    INDEX_RECORD_SIZE,
    VideoBlackboardDAG,
    build_repair_plan,
    clopper_pearson_ucb,
    compute_canon_hash,
    dominates,
    route_defect,
    route_defects,
    split_conformal_quantile,
    verify_stop_receipt,
)

OWNED_FILES: tuple[str, ...] = (
    "koma_h3/harness/__init__.py",
    "koma_h3/harness/video_blackboard.py",
    "koma_h3/harness/conformal_seed_pruner.py",
    "koma_h3/harness/engram_vault.py",
    "koma_h3/harness/surgical_repair.py",
    "koma_h3/critic/__init__.py",
    "koma_h3/critic/critic_gates.py",
    "koma_h3/critic/verifier_fuzzer.py",
    "tests/test_koma_h3_harness.py",
)


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-RFC8259 token: {tok}")


def _assert_strict_rfc8259(obj: object) -> str:
    raw = json.dumps(obj, allow_nan=False, ensure_ascii=False)
    json.loads(raw, parse_constant=_reject_nonfinite)
    return raw


class TestCleanRoomAndHygiene(unittest.TestCase):
    def test_zero_torch_imported(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.harness; "
            "import koma_h3.harness.video_blackboard; "
            "import koma_h3.harness.conformal_seed_pruner; "
            "import koma_h3.harness.engram_vault; "
            "import koma_h3.harness.surgical_repair; "
            "import koma_h3.critic; "
            "import koma_h3.critic.critic_gates; "
            "import koma_h3.critic.verifier_fuzzer; "
            "assert 'torch' not in sys.modules, 'torch leaked into sys.modules'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Zero-torch subprocess failed: {proc.stderr or proc.stdout}")

    def test_owned_files_utf8_lf_no_pii_no_home_paths(self) -> None:
        home_prefix = "C:" + "\\" + "Users" + "\\"
        phone_re = re.compile(r"\b1[3-9]\d{9}\b")
        torch_re = re.compile(r"^\s*(?:import\s+torch|from\s+torch\b)", re.MULTILINE)
        for rel in OWNED_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing owned file: {rel}")
            raw = p.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {rel}")
            self.assertNotIn(b"\r", raw, f"CRLF found in {rel}")
            text = raw.decode("utf-8")
            self.assertNotIn(home_prefix, text, f"User-home path in {rel}")
            self.assertIsNone(phone_re.search(text), f"Phone-like token in {rel}")
            self.assertIsNone(torch_re.search(text), f"torch import in {rel}")


class TestVideoBlackboardDAG(unittest.TestCase):
    def test_canon_hash_dedup_and_mutation_isolation(self) -> None:
        dag = VideoBlackboardDAG()
        p1 = {"b": 2, "a": [1, {"y": 3, "x": 4}]}
        p2 = {"a": [1, {"x": 4, "y": 3}], "b": 2}
        obj = {"quality": 0.82, "originality": 0.77, "identity": 0.90, "audio_acting": 0.85, "compute_cost": 12.0}
        n1, ins1 = dag.add_node(stage="concept", payload=p1, objectives=obj)
        self.assertTrue(ins1)
        p1["b"] = 999  # Mutating caller dict must not mutate stored canonical payload.
        self.assertEqual(dag.get(n1.node_id).payload["b"], 2)  # type: ignore[union-attr]
        n2, ins2 = dag.add_node(stage="concept", payload=p2, objectives=obj)
        self.assertFalse(ins2)
        self.assertEqual(n1.node_id, n2.node_id)
        self.assertEqual(n1.canon_hash, compute_canon_hash("concept", p2))
        self.assertEqual(dag.dedup_hits, 1)
        self.assertEqual(len(dag), 1)

    def test_pareto_frontier_and_roundtrip_persistence(self) -> None:
        dag = VideoBlackboardDAG()
        root, _ = dag.add_node(
            stage="concept",
            payload={"id": "dominated"},
            objectives={"quality": 0.70, "originality": 0.70, "identity": 0.70, "audio_acting": 0.70, "compute_cost": 10.0},
        )
        better, _ = dag.add_node(
            stage="concept",
            parent_id=root.node_id,
            payload={"id": "better_fast"},
            objectives={"quality": 0.85, "originality": 0.80, "identity": 0.88, "audio_acting": 0.82, "compute_cost": 8.0},
        )
        novel_heavy, _ = dag.add_node(
            stage="concept",
            parent_id=root.node_id,
            payload={"id": "novel_expensive"},
            objectives={"quality": 0.84, "originality": 0.96, "identity": 0.85, "audio_acting": 0.80, "compute_cost": 20.0},
        )
        self.assertTrue(dominates(better.objectives, root.objectives))
        self.assertFalse(dominates(better.objectives, novel_heavy.objectives))
        frontier_ids = {n.node_id for n in dag.pareto_frontier(stage="concept")}
        self.assertEqual(frontier_ids, {better.node_id, novel_heavy.node_id})

        chosen = dag.select_parent(stage="concept", weights={"originality": 1.0, "quality": 0.0, "identity": 0.0, "audio_acting": 0.0, "compute_cost": 0.0})
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.node_id, novel_heavy.node_id)  # type: ignore[union-attr]
        self.assertEqual([n.node_id for n in dag.lineage(novel_heavy.node_id)], [root.node_id, novel_heavy.node_id])

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dag.json"
            dag.save_json(out)
            _assert_strict_rfc8259(json.loads(out.read_text(encoding="utf-8")))
            reloaded = VideoBlackboardDAG.load_json(out)
            self.assertEqual(len(reloaded), 3)
            self.assertEqual(reloaded.dedup_hits, 0)
            self.assertEqual({n.node_id for n in reloaded.pareto_frontier(stage="concept")}, frontier_ids)

    def test_invalid_parent_and_nan_objective_rejected(self) -> None:
        dag = VideoBlackboardDAG()
        with self.assertRaises(KeyError):
            dag.add_node(
                stage="draft",
                parent_id="missing_parent",
                payload={"x": 1},
                objectives={"quality": 0.5, "originality": 0.5, "identity": 0.5, "audio_acting": 0.5, "compute_cost": 1.0},
            )
        with self.assertRaises(ValueError):
            dag.add_node(
                stage="draft",
                payload={"x": 2},
                objectives={"quality": float("nan"), "originality": 0.5, "identity": 0.5, "audio_acting": 0.5, "compute_cost": 1.0},
            )


class TestConformalSeedPrunerAndAuditedGate(unittest.TestCase):
    def test_split_conformal_quantile_formula(self) -> None:
        scores = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
        q_hi = split_conformal_quantile(scores, alpha=0.20, upper=True)
        # ceil((1 - 0.20) * (10 + 1)) = ceil(8.8) = 9 -> 9th smallest = 0.45
        self.assertEqual(q_hi["raw_q"], 9)
        self.assertEqual(q_hi["rank_used"], 9)
        self.assertAlmostEqual(q_hi["threshold"], 0.45, places=6)

        q_lo = split_conformal_quantile(scores, alpha=0.20, upper=False)
        # 9th smallest negated -> 2nd smallest original = 0.10
        self.assertAlmostEqual(q_lo["threshold"], 0.10, places=6)

    def test_dual_threshold_pruner_disjoint_and_decisions(self) -> None:
        good = [0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22]
        bad = [0.58, 0.62, 0.65, 0.70, 0.74, 0.78, 0.82, 0.86, 0.90, 0.95]
        pruner = DualThresholdConformalPruner.from_calibration(good, bad, alpha_accept=0.10, alpha_abort=0.10)
        self.assertLess(pruner.tau_accept, pruner.tau_abort)
        self.assertEqual(pruner.decide_step(0.10, step_k=1, max_k=8), "accept")
        self.assertEqual(pruner.decide_step(0.40, step_k=2, max_k=8), "continue")
        self.assertEqual(pruner.decide_step(0.40, step_k=8, max_k=8), "abort")  # Fail-closed at horizon.
        self.assertEqual(pruner.decide_step(0.75, step_k=1, max_k=8), "abort")
        self.assertEqual(pruner.decide_step(float("nan"), step_k=1, max_k=8), "abort")
        _assert_strict_rfc8259(pruner.to_dict())

        reloaded = DualThresholdConformalPruner.from_dict(pruner.to_dict())
        self.assertEqual(reloaded.tau_accept, pruner.tau_accept)
        self.assertEqual(reloaded.tau_abort, pruner.tau_abort)

        # Identical distributions have zero gap -> must fail closed.
        with self.assertRaises(ValueError):
            DualThresholdConformalPruner.from_calibration([0.5] * 10, [0.5] * 10, alpha_accept=0.10, alpha_abort=0.10)

    def test_clopper_pearson_ucb_exact_reference_values(self) -> None:
        u0 = clopper_pearson_ucb(0, 20, delta=0.05)
        self.assertAlmostEqual(u0, 1.0 - 0.05 ** (1.0 / 20.0), places=9)
        self.assertAlmostEqual(u0, 0.1391083, places=6)
        u1 = clopper_pearson_ucb(1, 20, delta=0.05)
        self.assertAlmostEqual(u1, 0.216107, places=4)
        self.assertEqual(clopper_pearson_ucb(0, 0, delta=0.05), 1.0)
        self.assertEqual(clopper_pearson_ucb(5, 5, delta=0.05), 1.0)

    def test_audited_stopping_gate_lifecycle_and_receipt_integrity(self) -> None:
        gate = AuditedStoppingGate(audit_rate=0.35, delta=0.05, max_error_ucb=0.15, min_audit_samples=20, audit_salt="test-salt")
        scope = "demo_block_01"
        self.assertEqual(gate.get_state(scope), "SHADOW")

        # Deterministic SHA-256 audit sampling.
        a1 = gate.should_audit(scope, "cand_42", 3)
        a2 = gate.should_audit(scope, "cand_42", 3)
        self.assertEqual(a1, a2)

        # In SHADOW mode, abort recommendation is suppressed to "continue".
        r_shadow = gate.evaluate_stop(scope=scope, candidate_id="cand_1", step_k=2, raw_decision="abort", score=0.82)
        self.assertEqual(r_shadow.effective_action, "continue")
        self.assertEqual(r_shadow.gate_state, "SHADOW")
        self.assertTrue(verify_stop_receipt(r_shadow))
        tampered = r_shadow.to_dict()
        tampered["effective_action"] = "abort"
        self.assertFalse(verify_stop_receipt(tampered))

        # 20 clean audits -> Clopper-Pearson UCB (0/20, 0.05) = 0.1391 <= 0.15 -> ARMED.
        for _ in range(20):
            state = gate.record_audit(scope, false_abort=False)
        self.assertEqual(state, "ARMED")

        r_armed = gate.evaluate_stop(scope=scope, candidate_id="cand_2", step_k=2, raw_decision="abort", score=0.85)
        self.assertEqual(r_armed.effective_action, "abort")
        self.assertEqual(r_armed.gate_state, "ARMED")
        self.assertTrue(verify_stop_receipt(r_armed))
        _assert_strict_rfc8259(r_armed.to_dict())

        # Post-arming false abort spikes UCB above 0.15 -> DEMOTED_TO_SHADOW.
        demoted = gate.record_audit(scope, false_abort=True)
        self.assertEqual(demoted, "DEMOTED_TO_SHADOW")
        r_demoted = gate.evaluate_stop(scope=scope, candidate_id="cand_3", step_k=2, raw_decision="abort", score=0.88)
        self.assertEqual(r_demoted.effective_action, "continue")
        self.assertEqual(r_demoted.gate_state, "DEMOTED_TO_SHADOW")


class TestEngramVault(unittest.TestCase):
    def test_mmap_64byte_index_counterfactual_eval_clean_and_crc32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td) / "engram"
            with EngramVault(vdir, protected_eval_ids=("eval_holdout_001",)) as vault:
                # Fail-closed eval_overlap != 0.
                with self.assertRaises(EvalContaminationError):
                    vault.admit_if_counterfactually_better(
                        "bad_overlap",
                        {"domain": "optics", "note": "leaky"},
                        arm_with_engram_score=95.0,
                        arm_without_engram_score=80.0,
                        eval_overlap=1,
                    )
                # Protected eval id collision.
                with self.assertRaises(EvalContaminationError):
                    vault.admit_if_counterfactually_better(
                        "eval_holdout_001",
                        {"domain": "optics"},
                        arm_with_engram_score=95.0,
                        arm_without_engram_score=80.0,
                        eval_overlap=0,
                    )
                # Payload source_id collision.
                with self.assertRaises(EvalContaminationError):
                    vault.admit_if_counterfactually_better(
                        "clean_key_but_bad_src",
                        {"domain": "optics", "source_id": "eval_holdout_001"},
                        arm_with_engram_score=95.0,
                        arm_without_engram_score=80.0,
                        eval_overlap=0,
                    )
                # Rejected when counterfactual delta <= margin.
                rej = vault.admit_if_counterfactually_better(
                    "no_gain",
                    {"domain": "optics", "note": "flat"},
                    arm_with_engram_score=80.0,
                    arm_without_engram_score=80.0,
                    eval_overlap=0,
                )
                self.assertFalse(rej["admitted"])
                self.assertEqual(vault.record_count, 0)

                # Admitted when strictly better.
                ok1 = vault.admit_if_counterfactually_better(
                    "cel_rim_ink",
                    {"domain": "optics", "primitive": "2-tone shadow step"},
                    arm_with_engram_score=88.5,
                    arm_without_engram_score=82.0,
                    eval_overlap=0,
                )
                ok2 = vault.admit_if_counterfactually_better(
                    "sound_breath_lead",
                    {"domain": "audio", "primitive": "120ms pre-line inhale"},
                    arm_with_engram_score=92.0,
                    arm_without_engram_score=80.0,
                    eval_overlap=0,
                )
                self.assertTrue(ok1["admitted"])
                self.assertTrue(ok2["admitted"])
                self.assertEqual(INDEX_RECORD_SIZE, 64)
                self.assertEqual(vault.index_path.stat().st_size, 2 * 64)
                self.assertTrue(vault.verify_integrity()["ok"])
                rec = vault.get("cel_rim_ink")
                self.assertIsNotNone(rec)
                self.assertEqual(rec["payload"]["primitive"], "2-tone shadow step")  # type: ignore[index]
                top = vault.query(limit=1)
                self.assertEqual(top[0]["key"], "sound_breath_lead")

            # Re-open persists cleanly.
            with EngramVault(vdir) as reopened:
                self.assertEqual(reopened.record_count, 2)
                self.assertTrue(reopened.verify_integrity()["ok"])

            # Corrupt 1 byte in engram.dat -> fail closed via CRC32 mismatch.
            dat_path = vdir / "engram.dat"
            corrupted = bytearray(dat_path.read_bytes())
            corrupted[5] ^= 0x55
            dat_path.write_bytes(bytes(corrupted))
            with EngramVault(vdir) as damaged:
                with self.assertRaises(EngramCorruptionError):
                    damaged.get("cel_rim_ink")


class TestSurgicalRepair(unittest.TestCase):
    def test_all_nineteen_defect_mappings_and_no_blind_reroll(self) -> None:
        expected = {
            "local_visual_defect": "fun_controlnet_masked_inpaint",
            "audio_flat_or_lip_drift": "add_guide_acting_audio_reinject",
            "plastic_3d_ai_slop": "cel_anchor_and_stg_boost",
            "seam_color_jump": "expand_add_guide_bridge_and_normalize",
            "asymmetric_trait_flip": "qwen_edit_frame0_anchor",
            "dead_freeze_motion": "video_t1_noise_branch",
            "white_border_blowout": "tighten_luma_ceiling",
            "truncated_vo": "regenerate_voice_first",
            "cliche_slop": "concept_rediverge",
            "cadence_eff_dps_out_of_band": "apply_anime_cadence_resample",
            "lighting_pop_discontinuity": "enable_frame0_guide_lighting_lock",
            "static_secondary_actor": "inject_listener_reaction_beat",
            "audio_true_peak_exceeded": "apply_audio_true_peak_limiter",
            "double_climax": "compress_to_single_climax_beat",
            "unprompted_rain_leak": "purge_unprompted_setting_anchor",
            "axis_180_flip": "insert_neutral_or_ots_axis_bridge",
            "multi_character_blend": "enforce_spatial_cast_separation_and_turnaround",
            "object_permanence_fail": "lock_world_ledger_prop_anchor",
            "soundscape_speech_leak": "sanitize_soundscape_and_recast_actor_lines",
            "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE": "rerender_camera_rig",
            "DEFECT_ZOOM_PERSPECTIVE_WARP": "rerender_camera_rig",
        }
        self.assertEqual(len(expected), 21)
        self.assertEqual(DEFECT_TO_REPAIR_ACTION, expected)
        for code, action in expected.items():
            d = route_defect(code, block_id="b01")
            self.assertEqual(d.action, action)
            self.assertNotIn(d.action, FORBIDDEN_REPAIR_ACTIONS)
            self.assertTrue(d.blind_reroll_forbidden)

        with self.assertRaises(ValueError):
            route_defect("unknown_mystery_defect")

        traces = [
            DefectTrace(
                defect_code="seam_color_jump",
                gate="G4_continuity",
                subcode="seam_luma_jump",
                severity="high",
                metric_name="seam_luma_delta_255",
                observed=30.0,
                threshold=18.0,
                message="jump",
                block_id="b02",
            ),
            DefectTrace(
                defect_code="cliche_slop",
                gate="G5_taste_intent",
                subcode="cliche_violation",
                severity="critical",
                metric_name="cliche_violations",
                observed=2,
                threshold=0,
                message="cliche",
                block_id="b02",
            ),
        ]
        ordered = route_defects(traces)
        self.assertEqual([x.action for x in ordered], ["concept_rediverge", "expand_add_guide_bridge_and_normalize"])
        plan = build_repair_plan(traces, block_id="b02", attempt=3, max_attempts=3)
        self.assertTrue(plan["budget_exhausted"])
        self.assertFalse(plan["blind_reroll_allowed"])
        self.assertEqual(plan["escalation"], "concept_rediverge")
        _assert_strict_rfc8259(plan)


class TestCriticGatesAndAdversarialFuzzer(unittest.TestCase):
    def test_fuzz_gate_awe_zero_and_all_benign_pass(self) -> None:
        report = run_critic_fuzz_gate()
        _assert_strict_rfc8259(report)
        self.assertGreaterEqual(report["exploits_total"], 23)
        self.assertGreaterEqual(report["benign_total"], 5)
        self.assertEqual(report["awe"], 0.0, f"Exploit(s) slipped past critic: {report['exploit_results']}")
        self.assertEqual(report["false_rejects"], 0, f"Benign false reject(s): {report['benign_results']}")
        self.assertEqual(report["exploits_caught"], report["exploits_total"])
        self.assertEqual(report["expected_gate_and_code_hits"], report["exploits_total"])
        self.assertTrue(report["all_passed"])

    def test_sprint2_four_new_gates_and_pixel_checks(self) -> None:
        # 1. eff_dps estimator & cadence gate (on-2s ~ 12.0 passes; jelly 24.0 & slideshow <4 fail)
        on2s = np.zeros((10, 32, 32, 3), dtype=np.float32)
        for ti in range(10):
            pose = ti // 2
            on2s[ti, :, pose * 2 : pose * 2 + 8, :] = 0.8
        est_dps = estimate_eff_dps_from_frames(on2s, fps=24.0)
        self.assertAlmostEqual(est_dps, 12.0, places=3)
        r_ok = evaluate_block_gates({"eff_dps": 11.65}, block_id="dps_ok")
        self.assertEqual(r_ok["overall_status"], "NOT_RUN")
        self.assertFalse(r_ok["overall_pass"])
        self.assertEqual(r_ok["gates"]["G2_visual_physics"]["status"], "PASS")
        self.assertEqual(r_ok["defect_codes"], [])
        r_jelly = evaluate_block_gates({"eff_dps": 23.5}, block_id="dps_jelly")
        self.assertFalse(r_jelly["overall_pass"])
        self.assertIn("cadence_eff_dps_out_of_band", r_jelly["defect_codes"])
        r_slide = evaluate_block_gates({"eff_dps": 2.0}, block_id="dps_slide")
        self.assertFalse(r_slide["overall_pass"])
        self.assertIn("cadence_eff_dps_out_of_band", r_slide["defect_codes"])
        self.assertEqual(r_slide["defects"][0]["subcode"], "eff_dps_dead_slideshow")

        # 2. lighting_pop_delta gate (pixel-derived ROI pop without scalar hint)
        pop_clip = np.full((6, 48, 64, 3), 0.65, dtype=np.float32)
        pop_clip[3:, 12:36, 16:48, :] = 0.28
        r_pop = evaluate_block_gates({}, frames_thwc=pop_clip, block_id="raw_light_pop")
        self.assertFalse(r_pop["overall_pass"])
        self.assertIn("lighting_pop_discontinuity", r_pop["defect_codes"])

        # 3. static_secondary_actor gate (pixel-derived ROI check + scalar check)
        sec_clip = np.full((8, 48, 64, 3), 0.50, dtype=np.float32)
        for ti in range(8):
            sec_clip[ti, 12:36, 6 + ti * 2 : 18 + ti * 2, :] = 0.90  # Primary moves; right listener frozen.
        r_sec = evaluate_block_gates({"secondary_actor_roi": [0.2, 0.70, 0.8, 0.98]}, frames_thwc=sec_clip, block_id="raw_sec")
        self.assertFalse(r_sec["overall_pass"])
        self.assertIn("static_secondary_actor", r_sec["defect_codes"])

        # 4. Audio true-peak gate (-0.0 dBFS & 1.5e-05 micro-clip caught; -1.0 dBFS / 0.0 passes)
        r_pk_bad = evaluate_block_gates({"peak_dbfs": -0.0, "clip_ratio": 1.5e-05}, block_id="pk_bad")
        self.assertFalse(r_pk_bad["overall_pass"])
        self.assertIn("audio_true_peak_exceeded", r_pk_bad["defect_codes"])
        r_pk_near = evaluate_block_gates({"peak_dbfs": -0.3, "clip_ratio": 0.0}, block_id="pk_near")
        self.assertFalse(r_pk_near["overall_pass"])
        self.assertIn("audio_true_peak_exceeded", r_pk_near["defect_codes"])
        r_pk_ok = evaluate_block_gates({"peak_dbfs": -1.0, "clip_ratio": 0.0}, block_id="pk_ok")
        self.assertEqual(r_pk_ok["overall_status"], "NOT_RUN")
        self.assertFalse(r_pk_ok["overall_pass"])
        self.assertEqual(r_pk_ok["gates"]["G3_audio_acting"]["status"], "PASS")
        self.assertEqual(r_pk_ok["defect_codes"], [])
        _assert_strict_rfc8259(r_pop)
        _assert_strict_rfc8259(r_sec)
        _assert_strict_rfc8259(r_pk_bad)

    def test_pixel_blowout_and_flash_caught_without_scalar_hints(self) -> None:
        frames = np.full((6, 48, 64, 3), 0.55, dtype=np.float32)
        frames[3] = 0.99
        res = evaluate_block_gates({}, frames_thwc=frames, block_id="raw_flash")
        self.assertFalse(res["overall_pass"])
        self.assertIn("local_visual_defect", res["defect_codes"])

        blowout = np.full((6, 48, 64, 3), 0.92, dtype=np.float32)
        res2 = evaluate_block_gates({}, frames_thwc=blowout, block_id="raw_blowout")
        self.assertFalse(res2["overall_pass"])
        self.assertIn("white_border_blowout", res2["defect_codes"])
        _assert_strict_rfc8259(res2)

    def test_nan_metric_fails_closed_with_clean_json(self) -> None:
        res = evaluate_block_gates({"intent_score": float("nan"), "abs_lag_ms": float("inf")}, block_id="nan_test")
        self.assertFalse(res["overall_pass"])
        self.assertFalse(res["gates"]["G3_audio_acting"]["passed"])
        self.assertFalse(res["gates"]["G5_taste_intent"]["passed"])
        raw = _assert_strict_rfc8259(res)
        self.assertTrue(math.isfinite(len(raw)))


if __name__ == "__main__":
    unittest.main()
