# SPDX-License-Identifier: Apache-2.0
"""Phase 2 tests: Grounded World Memory, DipMem, GVC scheduler, Repair DAG & 0-diff check."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.contracts import OPTICS_DEFECT_CODES, WorldMemoryProtocol
from koma_h3.harness.anytime_director import (
    AnytimeDirector,
    ConformalPrunerAdapter,
    SurgicalRepairAdapter,
    UCB1DirectionSelector,
    record_reflection_delta_credit,
)
from koma_h3.harness.repair_dag import (
    MaskedRepairDescriptor,
    RepairBlackboardDAG,
    RepairDeadlockError,
    build_isolated_repair_context,
    decide_giver_repair_tier,
    verify_masked_background_zero_diff,
)
from koma_h3.harness.surgical_repair import (
    BoundedRepairExecutor,
    DEFECT_TO_REPAIR_ACTION,
    check_monotonic_no_longer_cut,
    route_defect,
)
from koma_h3.harness.video_blackboard import VideoBlackboardDAG
from koma_h3.memory import (
    DipMemShotSink,
    GVCScheduler,
    GroundedWorldLedger,
    ProvenanceFact,
    ShotWorkItem,
    WorldStateSnapshot,
    build_foreground_overlap_dag,
    detect_turn_away_reset_hints,
    order_shots_groundshot,
)
from koma_h3.wish_brain.world_state_ledger import (
    WorldStateLedger,
    WorldStateSnapshot as FacadeSnapshot,
)

_OWNED_CAPS: dict[str, int] = {
    "koma_h3/memory/__init__.py": 120,
    "koma_h3/memory/world_ledger.py": 420,
    "koma_h3/memory/gvc_scheduler.py": 340,
    "koma_h3/wish_brain/world_state_ledger.py": 200,
    "koma_h3/harness/repair_dag.py": 420,
    "koma_h3/harness/video_blackboard.py": 500,
    "koma_h3/harness/_director_adapters.py": 300,
    "koma_h3/harness/_director_render.py": 300,
    "koma_h3/harness/_director_loop.py": 350,
    "koma_h3/harness/anytime_director.py": 450,
    "koma_h3/harness/_repair_actions.py": 250,
    "koma_h3/harness/surgical_repair.py": 480,
}


def _strict_json(obj: object) -> None:
    json.dumps(obj, allow_nan=False, ensure_ascii=False)


class TestGroundedWorldMemoryAndDipMem(unittest.TestCase):
    def test_scene_event_separation_and_immutability(self) -> None:
        ledger = GroundedWorldLedger()
        self.assertIsInstance(ledger, WorldMemoryProtocol)
        fact_s = ledger.record_scene_fact(
            "station_platform",
            "architecture",
            "wet_concrete_sliding_glass",
            anchor_ref="demo_assets/station_s0.png",
        )
        self.assertEqual(fact_s.memory_plane, "scene")
        with self.assertRaises(ValueError):
            ledger.record_scene_fact("station_platform", "architecture", "desert_sand")
        # Dynamic Event Memory supersedes cleanly via event chain.
        ev1 = ledger.record_event_fact("akira_demo", "outfit", "navy_jacket", shot_id="shot_00", shot_index=0, anchor_ref="anchor:akira_s0")
        ev2 = ledger.record_event_fact("akira_demo", "outfit", "rain_trench_coat", shot_id="shot_04", shot_index=4, anchor_ref="anchor:akira_s4")
        self.assertEqual(ev2.supersedes_fact_id, ev1.fact_id)
        self.assertEqual(ev2.memory_plane, "event")

    def test_ten_shot_prop_handoff_costume_change_and_bounded_recall(self) -> None:
        ledger = GroundedWorldLedger(max_descriptors_per_shot=3)
        # 10-shot sequence: prop handoff at shot 3, costume change at shot 6, unrelated bystander at shot 8.
        ledger.advance_block(
            "shot_00",
            {"active_location": "station_platform", "lighting_state": "overcast_dusk", "prop_states": {"brass_key": "held_by_akira"}},
            location="station_platform", active_props=("brass_key",), anchor_ref="anchor:shot_00",
            entities=("akira_demo", "brass_key"), reason="initial_establish",
        )
        ledger.advance_block(
            "shot_01", {"prop_states": {"umbrella": "closed"}},
            location="station_platform", active_props=("brass_key", "umbrella"),
            anchor_ref="anchor:shot_01", dependencies=("shot_00",), entities=("akira_demo", "umbrella"),
            reason="carry_props",
        )
        ledger.advance_block(
            "shot_02", {"character_marks_or_injuries": {"akira_demo": "wet_sleeve"}},
            location="station_platform", active_props=("brass_key", "umbrella"),
            anchor_ref="anchor:shot_02", dependencies=("shot_01",), entities=("akira_demo",),
            reason="rain_splash",
        )
        # Shot 3: prop handoff brass_key -> ren_demo
        ledger.advance_block(
            "shot_03", {"prop_states": {"brass_key": "held_by_ren"}},
            location="station_platform", active_props=("brass_key", "umbrella"),
            anchor_ref="anchor:shot_03_handoff", dependencies=("shot_00",),
            entities=("akira_demo", "ren_demo", "brass_key"),
            event_facts=({"entity_id": "brass_key", "attribute": "owner", "value": "ren_demo", "anchor_ref": "anchor:shot_03_handoff"},),
            reason="revert: prop_handoff_to_ren",
        )
        # Shot 4 & 5: unrelated side subplot entity (must NOT leak into akira/brass_key dependency recall!)
        ledger.advance_block(
            "shot_04", {"prop_states": {"ticket_stub": "dropped"}},
            location="station_platform", active_props=("brass_key", "umbrella", "ticket_stub"),
            anchor_ref="anchor:shot_04_ticket", entities=("commuter_extra", "ticket_stub"),
            reason="extra_passes_by",
        )
        ledger.advance_block(
            "shot_05", {"prop_states": {"poster": "torn"}},
            location="station_platform", active_props=("brass_key", "umbrella", "ticket_stub", "poster"),
            anchor_ref="anchor:shot_05_poster", entities=("vendor_extra", "poster"),
            reason="vendor_stall",
        )
        # Shot 6: costume change for akira_demo (post-state-change anchor must beat stale shot 0!)
        ledger.advance_block(
            "shot_06", {"character_marks_or_injuries": {"akira_demo": "red_raincoat_changed"}},
            location="station_platform", active_props=("brass_key", "umbrella", "ticket_stub", "poster"),
            anchor_ref="anchor:shot_06_costume_change", dependencies=("shot_02",),
            entities=("akira_demo",),
            event_facts=({"entity_id": "akira_demo", "attribute": "costume", "value": "red_raincoat", "anchor_ref": "anchor:shot_06_costume_change"},),
            reason="revert: costume_change_red_raincoat",
        )
        for idx in (7, 8, 9):
            ledger.advance_block(
                f"shot_{idx:02d}",
                no_op_reason="unrelated_cutaway_hold" if idx == 8 else "",
                event_facts=({"entity_id": f"bystander_{idx}", "attribute": "pose", "value": "walking"},) if idx != 8 else (),
                anchor_ref="" if idx == 8 else f"anchor:shot_{idx:02d}",
                entities=(f"bystander_{idx}",) if idx != 8 else (),
            )

        # Post-state-change anchor lookup (never stale shot 0 after costume change / handoff!)
        anc_akira_before = ledger.recall_latest_state_anchor("akira_demo", as_of_shot=2)
        anc_akira_after = ledger.recall_latest_state_anchor("akira_demo", as_of_shot=9)
        self.assertIsNotNone(anc_akira_before)
        self.assertIsNotNone(anc_akira_after)
        self.assertEqual(anc_akira_before["anchor_ref"], "anchor:shot_02")  # type: ignore[index]
        self.assertEqual(anc_akira_after["anchor_ref"], "anchor:shot_06_costume_change")  # type: ignore[index]
        self.assertNotEqual(anc_akira_after["shot_id"], "shot_00")  # type: ignore[index]

        anc_key = ledger.recall_latest_state_anchor("brass_key", as_of_shot=9)
        self.assertIsNotNone(anc_key)
        self.assertEqual(anc_key["anchor_ref"], "anchor:shot_03_handoff")  # type: ignore[index]

        # Bounded dependency recall (NOT naive recency: bystander_9 & vendor_extra excluded!)
        sub = ledger.select_dependency_subgraph("shot_09", entities=("akira_demo", "brass_key"), dependencies=("shot_06", "shot_03"), max_facts=5, max_hops=2)
        self.assertTrue(sub["bounded"])
        self.assertLessEqual(len(sub["event_facts"]) + len(sub["scene_facts"]), 5)
        recalled_entities = {f["entity_id"] for f in sub["event_facts"]}
        self.assertNotIn("bystander_9", recalled_entities)
        self.assertNotIn("vendor_extra", recalled_entities)
        self.assertIn("akira_demo", sub["recalled_anchors"])
        self.assertEqual(sub["recalled_anchors"]["akira_demo"]["anchor_ref"], "anchor:shot_06_costume_change")

        # DipMem strictly bounded: 1 anchor + K=3 descriptors per shot -> <= 4 * 10 = 40 entries
        self.assertEqual(ledger.dip_mem.shot_count(), 10)
        self.assertLessEqual(ledger.dip_mem.total_entries(), 10 * (1 + 3))
        _strict_json(ledger.to_dict())

    def test_dipmem_diversity_eviction_and_hollow_commit_rejection(self) -> None:
        sink = DipMemShotSink(max_descriptors=2)
        sink.record_shot(
            "s1",
            anchor_ref="anchor:s1",
            descriptors=[
                {"descriptor_id": "d1", "summary": "rain coat", "tags": ["coat", "rain"]},
                {"descriptor_id": "d2", "summary": "rain coat dup", "tags": ["coat", "rain"]},
                {"descriptor_id": "d3", "summary": "brass key", "tags": ["key", "prop"]},
            ],
        )
        got = sink.get_shot("s1")
        assert got is not None
        self.assertEqual(len(got["descriptors"]), 2)
        self.assertEqual(sink.evicted_count, 1)
        all_tags = {t for d in got["descriptors"] for t in d["tags"]}
        self.assertIn("key", all_tags)
        self.assertIn("coat", all_tags)

        # Strict GroundedWorldLedger rejects hollow {} even with reason="oops"
        strict = GroundedWorldLedger()
        with self.assertRaises(ValueError):
            strict.advance_block("b1", {})
        with self.assertRaises(ValueError):
            strict.advance_block("b1", {}, reason="oops")
        snap = strict.advance_block("b1", {}, no_op_reason="static_establishing_hold")
        self.assertEqual(snap.no_op_reason, "static_establishing_hold")

        # Backward-compat facade rejects bare {} but preserves legacy reason-tagged {}
        self.assertIs(FacadeSnapshot, WorldStateSnapshot)
        compat = WorldStateLedger()
        with self.assertRaises(ValueError):
            compat.advance_block("b1", {})
        ok_legacy = compat.advance_block("b1", {}, reason="continue_rain")
        self.assertEqual(ok_legacy.no_op_reason, "continue_rain")


class TestGVCScheduler(unittest.TestCase):
    def test_groundshot_ordering_cycle_check_and_turn_away_reset(self) -> None:
        shots = [
            ShotWorkItem("cu_hand", duration_s=6.0, shot_role="closeup", location="hall", entities=("akira",), foreground_props=("key",)),
            ShotWorkItem("insert_key", duration_s=6.0, shot_role="insert", location="hall", foreground_props=("key",), depends_on=("cu_hand",)),
            ShotWorkItem("est_hall", duration_s=18.0, shot_role="establishing", location="hall", entities=("akira",), foreground_props=("door",)),
            ShotWorkItem("med_walk", duration_s=16.0, shot_role="medium", location="hall", entities=("akira",), foreground_props=("key",)),
            ShotWorkItem("med_alley", duration_s=25.0, shot_role="medium", location="alley", entities=("ren",), depends_on=("insert_key",)),
        ]
        ordered = order_shots_groundshot(shots)
        ids = [s.shot_id for s in ordered]
        self.assertLess(ids.index("est_hall"), ids.index("cu_hand"))
        self.assertLess(ids.index("cu_hand"), ids.index("insert_key"))

        fg_dag = build_foreground_overlap_dag(ordered)
        self.assertIn("key", fg_dag["tracked_props"])
        self.assertGreaterEqual(len(fg_dag["edges"]), 1)

        # Cumulative same-scene duration in "hall" = 18+16+6+6 = 46s > 40s -> emits turn_away_reset hint!
        hints = detect_turn_away_reset_hints(ordered, threshold_s=40.0)
        self.assertEqual(len(hints), 1)
        self.assertEqual(hints[0]["hint"], "turn_away_reset")
        self.assertEqual(hints[0]["location"], "hall")
        self.assertGreater(hints[0]["cumulative_scene_s"], 40.0)

        # Cycle raises ValueError
        cyc = [
            ShotWorkItem("a", duration_s=5.0, depends_on=("b",)),
            ShotWorkItem("b", duration_s=5.0, depends_on=("a",)),
        ]
        with self.assertRaises(ValueError):
            order_shots_groundshot(cyc)

    def test_gvc_rollback_prevents_downstream_pollution(self) -> None:
        ledger = GroundedWorldLedger()
        shots = [
            ShotWorkItem("est_room", duration_s=8.0, shot_role="establishing", location="room", entities=("akira",), foreground_props=("mug",)),
            ShotWorkItem("cu_corrupt", duration_s=6.0, shot_role="closeup", location="room", entities=("akira",), foreground_props=("mug",), depends_on=("est_room",)),
            ShotWorkItem("cu_after", duration_s=6.0, shot_role="closeup", location="room", entities=("akira",), foreground_props=("mug",), depends_on=("cu_corrupt",)),
        ]
        def _gen(shot: ShotWorkItem, ctx: dict) -> dict:
            return {"shot_id": shot.shot_id, "ctx_entities": ctx["entities"]}

        def _ver(shot: ShotWorkItem, cand: dict, ctx: dict) -> dict:
            _ = (cand, ctx)
            if shot.shot_id == "cu_corrupt":
                return {"passed": False, "reason": "identity_drift"}
            return {"passed": True}

        def _commit(shot: ShotWorkItem, cand: dict) -> dict:
            _ = cand
            return {
                "transitions": {"prop_states": {"mug": f"state_from_{shot.shot_id}"}},
                "location": shot.location,
                "active_props": shot.foreground_props,
                "anchor_ref": f"anchor:{shot.shot_id}",
                "dependencies": shot.depends_on,
                "entities": shot.entities,
                "reason": f"revert: update_{shot.shot_id}",
            }

        sched = GVCScheduler()
        rep = sched.run(shots, ledger, _gen, _ver, commit_builder=_commit, max_retries_per_shot=1, stop_on_failure=False)
        self.assertEqual(rep["unverified_commits"], 0)
        self.assertEqual(rep["committed_shots"], ["est_room"])
        self.assertEqual([f["shot_id"] for f in rep["failed_shots"]], ["cu_corrupt"])
        self.assertEqual(rep["blocked_shots"], ["cu_after"])
        self.assertEqual(rep["rollback_count"], 2)
        # Ledger contains ONLY est_room; zero leaked state from cu_corrupt or cu_after!
        self.assertEqual([s.block_id for s in ledger.snapshots], ["est_room"])
        self.assertEqual(ledger.current_snapshot().prop_states["mug"], "state_from_est_room")  # type: ignore[union-attr]
        _strict_json(rep)


class TestRepairDAGAndZeroDiff(unittest.TestCase):
    def test_repair_dag_extends_blackboard_and_detects_cycles_deadlocks(self) -> None:
        dag = RepairBlackboardDAG()
        self.assertIsInstance(dag, VideoBlackboardDAG)
        s1, _ = dag.register_stage_node(block_id="b1", stage="stage_1_keyframe", payload={"k": 1}, status="rejected")
        s2, _ = dag.register_stage_node(block_id="b1", stage="stage_2_av_diffusion", payload={"k": 2}, depends_on=(s1.node_id,), status="active")
        dl = dag.detect_cycle_or_deadlock()
        self.assertFalse(dl["ok"])
        self.assertEqual(dl["deadlocked_nodes"][0]["node_id"], s2.node_id)
        with self.assertRaises(RepairDeadlockError):
            dag.assert_no_deadlock()

        # Cycle check via dependency edges
        dag2 = RepairBlackboardDAG()
        a, _ = dag2.register_stage_node(block_id="b2", stage="stage_1_keyframe", payload={"id": "a"})
        b, _ = dag2.register_stage_node(block_id="b2", stage="stage_2_av_diffusion", payload={"id": "b"}, depends_on=(a.node_id,))
        dag2.add_dependency(b.node_id, a.node_id)
        cyc = dag2.detect_cycle_or_deadlock()
        self.assertTrue(cyc["has_cycle"])
        self.assertEqual(set(cyc["cycle_nodes"]), {a.node_id, b.node_id})

    def test_giver_l1_l2_max2_reword_isolated_ctx_and_optics_guard(self) -> None:
        # Both L1 & L2 defects -> L1 keyframe MUST run before expensive L2 video!
        t1 = decide_giver_repair_tier(["dead_freeze_motion", "asymmetric_trait_flip"], l1_resolved=False, reword_attempts=0)
        self.assertEqual(t1["tier"], "L1_keyframe")
        self.assertEqual(t1["stage"], "stage_1_keyframe")
        t2 = decide_giver_repair_tier(["dead_freeze_motion", "asymmetric_trait_flip"], l1_resolved=True, reword_attempts=0)
        self.assertEqual(t2["tier"], "L2_video")
        # max-2-reword escalation
        esc = decide_giver_repair_tier(["asymmetric_trait_flip"], l1_resolved=False, reword_attempts=2, max_reword_attempts=2)
        self.assertEqual(esc["escalation"], "structural_l1_regenerate")
        self.assertFalse(esc["allow_reword"])

        # Optics defects route to rerender_camera_rig and forbid masked inpaint!
        adapter = SurgicalRepairAdapter()
        for code in OPTICS_DEFECT_CODES:
            self.assertEqual(DEFECT_TO_REPAIR_ACTION[code], "rerender_camera_rig")
            self.assertEqual(route_defect(code).action, "rerender_camera_rig")
            self.assertEqual(adapter.route(code), "rerender_camera_rig")
            self.assertEqual(decide_giver_repair_tier([code])["action"], "rerender_camera_rig")
            with self.assertRaises(ValueError):
                MaskedRepairDescriptor(defect_code=code, frame_range=(0, 4), bbox_norm=(0.2, 0.2, 0.6, 0.6), repair_action="fun_controlnet_masked_inpaint")

        desc = MaskedRepairDescriptor(defect_code="local_visual_defect", frame_range=(2, 5), bbox_norm=(0.25, 0.25, 0.75, 0.75))
        ctx = build_isolated_repair_context("block_02", ["local_visual_defect"], desc.repair_action, masked_descriptor=desc, verified_neighbor_ids=["block_01", "block_02"])
        self.assertEqual(ctx["verified_neighbor_ids"], ["block_01"])
        self.assertTrue(ctx["prior_failed_sibling_context_dropped"])
        _strict_json(ctx)

    def test_verify_masked_background_zero_diff_pass_and_bleed_fail(self) -> None:
        before = np.full((6, 16, 16, 3), 100.0, dtype=np.float32)
        after_ok = before.copy()
        after_ok[2:4, 4:12, 4:12, :] = 180.0  # Edit strictly inside frame_range=(2,3) & bbox=(0.25,0.25,0.75,0.75)
        res_ok = verify_masked_background_zero_diff(before, after_ok, (0.25, 0.25, 0.75, 0.75), frame_range=(2, 3), tolerance=0.0)
        self.assertTrue(res_ok["passed"])
        self.assertFalse(res_ok["bleed_detected"])
        self.assertTrue(res_ok["roi_changed"])
        self.assertEqual(res_ok["nonzero_bg_pixels"], 0)

        # Bleed outside spatial bbox
        after_bleed_xy = after_ok.copy()
        after_bleed_xy[2, 0, 0, 0] = 101.0
        res_xy = verify_masked_background_zero_diff(before, after_bleed_xy, (0.25, 0.25, 0.75, 0.75), frame_range=(2, 3), tolerance=0.0)
        self.assertFalse(res_xy["passed"])
        self.assertTrue(res_xy["bleed_detected"])
        self.assertEqual(res_xy["nonzero_bg_pixels"], 1)

        # Bleed outside temporal frame_range
        after_bleed_t = after_ok.copy()
        after_bleed_t[0, 6, 6, 1] = 102.0
        res_t = verify_masked_background_zero_diff(before, after_bleed_t, (0.25, 0.25, 0.75, 0.75), frame_range=(2, 3), tolerance=0.0)
        self.assertFalse(res_t["passed"])
        self.assertEqual(res_t["nonzero_bg_pixels"], 1)

        # NaN fails closed
        bad_nan = after_ok.copy()
        bad_nan[2, 6, 6, 0] = float("nan")
        with self.assertRaises(ValueError):
            verify_masked_background_zero_diff(before, bad_nan, (0.25, 0.25, 0.75, 0.75), frame_range=(2, 3))

    def test_director_monotonic_rejection_bounded_caps_and_uncalibrated_pruner(self) -> None:
        # Uncalibrated-advisory defaults (BT-07)
        pruner_ad = ConformalPrunerAdapter()
        self.assertEqual(pruner_ad.calibration_status, "uncalibrated_advisory")
        self.assertFalse(pruner_ad.pruner.calibration_meta["calibrated"])  # type: ignore[index]

        # BoundedRepairExecutor caps: <=2 per defect, <=4 total
        ex = BoundedRepairExecutor(max_attempts_per_defect=2, max_total_repairs=4)
        rep = ex.run(["white_border_blowout", "dead_freeze_motion", "seam_color_jump"], lambda d, a: {"resolved": False})
        self.assertEqual(rep["total_repairs"], 4)
        self.assertTrue(rep["total_budget_exhausted"])
        self.assertTrue(all(e["attempts_used"] <= 2 for e in rep["escalations"]))

        # Monotonic check rejects repair that fixes blowout but regresses audio gate!
        calls: list[tuple[str, int, str | None]] = []

        def _regressing_renderer(block, attempt, seed, route, repair_action):
            calls.append((block.block_id, attempt, repair_action))
            if block.index == 0 and attempt == 0:
                return {"draft_score": 0.70, "border_luma_255": 248.0, "frozen_ratio": 0.1, "f0_pitch_iqr_st": 2.2, "abs_lag_ms": 10.0, "clip_ratio": 0.0, "mirrored_clip": False, "seam_luma_delta_255": 5.0, "intent_score": 90.0}
            if block.index == 0 and attempt == 1:
                return {"draft_score": 0.72, "border_luma_255": 180.0, "frozen_ratio": 0.1, "f0_pitch_iqr_st": 0.2, "abs_lag_ms": 80.0, "clip_ratio": 0.0, "mirrored_clip": False, "seam_luma_delta_255": 5.0, "intent_score": 90.0}
            return {"draft_score": 0.90, "border_luma_255": 180.0, "frozen_ratio": 0.1, "f0_pitch_iqr_st": 2.2, "abs_lag_ms": 10.0, "clip_ratio": 0.0, "mirrored_clip": False, "seam_luma_delta_255": 5.0, "intent_score": 90.0}

        res = AnytimeDirector(studio_root=REPO_ROOT).direct("做一个20秒日漫短片", dry_run=True, max_attempts_per_block=4, renderer_fn=_regressing_renderer)
        self.assertTrue(res.verified_pass)
        att1 = res.block_traces[0].attempts[1]
        self.assertFalse(att1["monotonic_accepted"])
        self.assertIn("gate_regression", att1["monotonic_reason"])
        self.assertEqual(res.sibling_backends["pruner_calibration_status"], "uncalibrated_advisory")
        self.assertEqual(res.sibling_backends["repair_dag"], "koma_h3.harness.repair_dag")
        self.assertTrue(res.repair_dag_summary["health"]["ok"])
        self.assertIsNotNone(UCB1DirectionSelector(["a"]).select())
        self.assertEqual(record_reflection_delta_credit([], "white_border_blowout", 0.5, 0.9)["outcome"], "improved")
        self.assertFalse(check_monotonic_no_longer_cut({"G2": False, "G3": True}, {"G2": True, "G3": False}, "white_border_blowout")["accepted"])


class TestPhase2HygieneAndLOC(unittest.TestCase):
    def test_lazy_imports_encoding_and_loc_caps(self) -> None:
        probe_pure = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.memory; "
            "import koma_h3.memory.world_ledger; "
            "import koma_h3.memory.gvc_scheduler; "
            "banned = ('torch', 'scipy', 'cv2', 'PIL', 'onnxruntime', 'diffusers', 'transformers', 'numpy'); "
            "leaked = [m for m in banned if m in sys.modules]; "
            "assert not leaked, f'memory_leaked={leaked}'; "
            "import koma_h3.wish_brain.world_state_ledger; "
            "import koma_h3.harness.repair_dag; "
            "import koma_h3.harness.video_blackboard; "
            "import koma_h3.harness.surgical_repair; "
            "import koma_h3.harness.anytime_director; "
            "heavy = ('torch', 'scipy', 'cv2', 'PIL', 'onnxruntime', 'diffusers', 'transformers'); "
            "leaked_h = [m for m in heavy if m in sys.modules]; "
            "assert not leaked_h, f'heavy_leaked={leaked_h}'; "
            "print('CLEAN')"
        )
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", probe_pure], env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, capture_output=True, text=True, encoding="utf-8", check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("CLEAN", proc.stdout)

        for rel, cap in _OWNED_CAPS.items():
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CR in {rel}")
            loc = len(raw.decode("utf-8").splitlines())
            self.assertLessEqual(loc, cap, f"{rel}: {loc} > {cap}")


if __name__ == "__main__":
    unittest.main()
