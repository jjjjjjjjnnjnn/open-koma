# SPDX-License-Identifier: Apache-2.0
"""Transactional RepairBlackboardDAG + BoundedRepairExecutor loop for AnytimeDirector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from koma_h3.audio_acting.acting_router import route_acting_audio
from koma_h3.contracts_types import (
    ClipCriticProtocol,
    OPTICS_DEFECT_CODES,
    RepairRouterProtocol,
    SeedPrunerProtocol,
)
from koma_h3.critic.temporal_audit import parse_freezedetect_log
from koma_h3.harness._director_render import RendererCallback
from koma_h3.harness.repair_dag import (
    RepairBlackboardDAG,
    build_isolated_repair_context,
    decide_giver_repair_tier,
)
from koma_h3.harness.surgical_repair import (
    BoundedRepairExecutor,
    RepairDirective,
    check_monotonic_no_longer_cut,
)
from koma_h3.runtime.native_engine import RENDER_STATUS_PLAN_ONLY
from koma_h3.wish_brain._director_ir_types import DirectorIR, NarrativeBlock

_AUDIO_ESCALATE_DEFECTS = frozenset({
    "audio_flat_or_lip_drift",
    "audio_flat_monotone",
    "silent_mouth_twitch",
    "truncated_vo",
})


@dataclass(frozen=True)
class BlockExecutionTrace:
    """Per-block draft, pruning, critic, and surgical repair execution trace."""

    block_id: str
    attempts: tuple[dict[str, Any], ...]
    final_status: str  # "passed" | "failed" | "plan_only"
    final_seed: int
    repairs_applied: tuple[str, ...]
    final_metrics: dict[str, Any]
    final_route: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "attempts": list(self.attempts),
            "final_status": self.final_status,
            "final_seed": self.final_seed,
            "repairs_applied": list(self.repairs_applied),
            "final_metrics": dict(self.final_metrics),
            "final_route": dict(self.final_route),
        }


def _evaluate_with_optional_report(
    critic: ClipCriticProtocol,
    block_id: str,
    metrics: Mapping[str, Any],
    *,
    border_luma_ceiling: float,
    planned_holds: Sequence[Any],
) -> tuple[bool, list[str], dict[str, bool]]:
    eval_report = getattr(critic, "evaluate_report", None)
    if callable(eval_report):
        gate_ok, defect_codes, gate_map = eval_report(block_id, metrics, border_luma_ceiling=border_luma_ceiling)
        defect_codes = list(defect_codes)
        gate_map = dict(gate_map)
    else:
        gate_ok, defect_codes = critic.evaluate(block_id, metrics, border_luma_ceiling=border_luma_ceiling)
        defect_codes = list(defect_codes)
        gate_map = {}

    if isinstance(metrics.get("freezedetect_log"), str):
        fz = parse_freezedetect_log(metrics["freezedetect_log"], planned_holds=planned_holds)
        if not fz["passed"]:
            gate_ok = False
            for dc in fz["defect_codes"]:
                if dc not in defect_codes:
                    defect_codes.append(dc)
    return bool(gate_ok), defect_codes, gate_map


def run_repair_dag_block_loop(
    *,
    director_ir: DirectorIR,
    render_cb: RendererCallback,
    pruner: SeedPrunerProtocol,
    critic: ClipCriticProtocol,
    repair_router: RepairRouterProtocol,
    eff_execution_mode: str,
    seed: int,
    max_attempts_per_block: int,
    rejected_trace: list[dict[str, Any]],
    world_ledger: Any | None = None,
) -> tuple[list[BlockExecutionTrace], bool, dict[str, Any]]:
    """Execute blocks through RepairBlackboardDAG + BoundedRepairExecutor + monotonic check."""
    dag = RepairBlackboardDAG()
    traces: list[BlockExecutionTrace] = []
    verified_ids: list[str] = []
    all_passed = True
    prev_finish_node_id: str | None = None
    max_att = max(1, int(max_attempts_per_block))
    max_repairs_allowed = max(0, min(4, max_att - 1)) if max_att <= 4 else 4

    for block in director_ir.blocks:
        attempts: list[dict[str, Any]] = []
        repairs_applied: list[str] = []
        current_route = dict(block.acting_route)
        block_seed = int(seed) + block.index * 101
        passed = False
        last_metrics: dict[str, Any] = {}

        # Stage 1 keyframe node registered per block and linked to prior block finish.
        s1_node, _ = dag.register_stage_node(
            block_id=block.block_id,
            stage="stage_1_keyframe",
            payload={"block_id": block.block_id, "attempt": 0, "seed": block_seed, "kind": "anchor"},
            depends_on=(prev_finish_node_id,) if prev_finish_node_id is not None else (),
            status="active",
        )

        # Initial draft attempt (attempt=0, repair_action=None)
        metrics = dict(render_cb(block, 0, block_seed, current_route, None))
        last_metrics = metrics
        if metrics.get("status") == RENDER_STATUS_PLAN_ONLY:
            attempts.append({"attempt": 0, "seed": block_seed, "status": RENDER_STATUS_PLAN_ONLY, "gate_pass": True, "defect_codes": []})
            dag.mark_status(s1_node.node_id, "accepted")
            s3_node, _ = dag.register_stage_node(block_id=block.block_id, stage="stage_3_finish", payload={"block_id": block.block_id, "status": RENDER_STATUS_PLAN_ONLY}, parent_id=s1_node.node_id, depends_on=(s1_node.node_id,), status="accepted")
            prev_finish_node_id = s3_node.node_id
            passed = True
        elif metrics.get("status") in ("runtime_unavailable", "blocked_dependency"):
            status_tag = str(metrics.get("status"))
            attempts.append({"attempt": 0, "seed": block_seed, "status": status_tag, "error": str(metrics.get("error") or status_tag), "gate_pass": False, "defect_codes": [status_tag]})
            dag.mark_status(s1_node.node_id, "rejected")
            passed = False
        else:
            draft_score = float(metrics.get("draft_score", 0.85))
            prune_decision = pruner.decide_step(draft_score, 0, max_att)
            gate_ok, defect_codes, gate_map = _evaluate_with_optional_report(
                critic, block.block_id, metrics,
                border_luma_ceiling=director_ir.border_luma_ceiling,
                planned_holds=director_ir.planned_holds,
            )
            init_rec: dict[str, Any] = {
                "attempt": 0, "seed": block_seed, "repair_action_applied": None,
                "draft_score": round(draft_score, 4), "prune_decision": prune_decision,
                "gate_pass": gate_ok, "defect_codes": list(defect_codes),
                "acting_mode": current_route.get("mode"), "acting_engine": current_route.get("engine"),
            }
            s2_node, _ = dag.register_stage_node(
                block_id=block.block_id, stage="stage_2_av_diffusion",
                payload={"block_id": block.block_id, "attempt": 0, "defects": list(defect_codes)},
                parent_id=s1_node.node_id, depends_on=(s1_node.node_id,), status="active",
            )
            if gate_ok and prune_decision != "abort":
                attempts.append(init_rec)
                dag.mark_status(s1_node.node_id, "accepted")
                dag.mark_status(s2_node.node_id, "accepted")
                passed = True
            else:
                primary_defect = defect_codes[0] if defect_codes else "local_visual_defect"
                first_action = repair_router.route(primary_defect, block_id=block.block_id)
                init_rec["routed_next_repair"] = first_action
                attempts.append(init_rec)
                dag.mark_status(s2_node.node_id, "rejected")
                rejected_trace.append({
                    "stage": "block_gate_repair", "block_id": block.block_id, "attempt": 0,
                    "defect_codes": list(defect_codes), "repair_action": first_action, "blind_seed_reroll": False,
                })
                if max_repairs_allowed >= 1:
                    state: dict[str, Any] = {
                        "gate_map": gate_map, "defects": list(defect_codes) or [primary_defect],
                        "metrics": metrics, "route": current_route, "passed": False,
                        "reword_attempts": 0, "l1_resolved": False, "last_node_id": s2_node.node_id,
                    }
                    executor = BoundedRepairExecutor(max_attempts_per_defect=2, max_total_repairs=max_repairs_allowed)

                    def _do_repair(directive: RepairDirective, rep_attempt: int) -> dict[str, Any]:
                        if state["passed"]:
                            return {"resolved": True}
                        routed_action = repair_router.route(directive.defect_code, block_id=block.block_id)
                        if directive.defect_code in OPTICS_DEFECT_CODES:
                            routed_action = "rerender_camera_rig"
                        giver = decide_giver_repair_tier(state["defects"], l1_resolved=state["l1_resolved"], reword_attempts=state["reword_attempts"])
                        ledger_sub = (
                            world_ledger.select_dependency_subgraph(block.block_id)
                            if (world_ledger is not None and hasattr(world_ledger, "select_dependency_subgraph"))
                            else None
                        )
                        iso_ctx = build_isolated_repair_context(
                            block.block_id, state["defects"], routed_action,
                            prompt_revision=rep_attempt, ledger_subgraph=ledger_sub, verified_neighbor_ids=verified_ids,
                        )
                        state["reword_attempts"] += 1
                        if directive.defect_code in _AUDIO_ESCALATE_DEFECTS:
                            state["route"] = route_acting_audio(
                                block.dialogue_zh, speaker_id=block.speaker_id, emotion=block.emotion,
                                acting_complexity=0.85, voice_ref_wav=block.ref_audio, voice_pref="auto",
                                critic_feedback=state["defects"], duration_s=block.duration_s,
                            ).to_dict()
                        att_idx = len(attempts)
                        repairs_applied.append(routed_action)
                        new_metrics = dict(render_cb(block, att_idx, block_seed, state["route"], routed_action))
                        new_score = float(new_metrics.get("draft_score", 0.85))
                        new_prune = pruner.decide_step(new_score, att_idx, max_att)
                        new_ok, new_defects, new_gate_map = _evaluate_with_optional_report(
                            critic, block.block_id, new_metrics,
                            border_luma_ceiling=director_ir.border_luma_ceiling,
                            planned_holds=director_ir.planned_holds,
                        )
                        mono = check_monotonic_no_longer_cut(
                            {**state["gate_map"], "defect_codes": state["defects"]},
                            {**new_gate_map, "defect_codes": new_defects},
                            directive.defect_code,
                        )
                        target_resolved = bool(mono["accepted"])
                        node_status = "accepted" if target_resolved else "rejected"
                        rep_node, _ = dag.register_stage_node(
                            block_id=block.block_id, stage=giver["stage"] if giver["stage"] in ("stage_1_keyframe", "stage_2_av_diffusion") else "stage_2_av_diffusion",
                            payload={"block_id": block.block_id, "attempt": att_idx, "action": routed_action, "defect": directive.defect_code, "isolated": iso_ctx["isolation_mode"]},
                            parent_id=s1_node.node_id, depends_on=(s1_node.node_id,), status=node_status,
                            tags=("monotonic_accepted",) if target_resolved else ("monotonic_rejected",),
                        )
                        state["last_node_id"] = rep_node.node_id
                        rec: dict[str, Any] = {
                            "attempt": att_idx, "seed": block_seed, "repair_action_applied": routed_action,
                            "draft_score": round(new_score, 4), "prune_decision": new_prune,
                            "gate_pass": new_ok and target_resolved, "defect_codes": list(new_defects),
                            "acting_mode": state["route"].get("mode"), "acting_engine": state["route"].get("engine"),
                            "giver_tier": giver["tier"], "monotonic_accepted": target_resolved,
                        }
                        if not (new_ok and target_resolved):
                            rec["monotonic_reason"] = mono["reason"]
                            rejected_trace.append({
                                "stage": "block_gate_repair", "block_id": block.block_id, "attempt": att_idx,
                                "defect_codes": list(new_defects), "repair_action": routed_action,
                                "monotonic_reason": mono["reason"], "blind_seed_reroll": False,
                            })
                        attempts.append(rec)
                        if target_resolved:
                            if giver["tier"] == "L1_keyframe":
                                state["l1_resolved"] = True
                            state["gate_map"] = new_gate_map
                            state["defects"] = list(new_defects)
                            state["metrics"] = new_metrics
                            if new_ok and new_prune != "abort":
                                state["passed"] = True
                        return {"resolved": target_resolved}

                    executor.run(list(defect_codes) or [primary_defect], _do_repair, block_id=block.block_id)
                    passed = bool(state["passed"])
                    current_route = state["route"]
                    last_metrics = state["metrics"]
                    if passed:
                        dag.mark_status(s1_node.node_id, "accepted")
            if passed:
                s3_node, _ = dag.register_stage_node(
                    block_id=block.block_id, stage="stage_3_finish",
                    payload={"block_id": block.block_id, "status": "accepted"},
                    parent_id=s1_node.node_id, depends_on=(s1_node.node_id,), status="accepted",
                )
                prev_finish_node_id = s3_node.node_id
                verified_ids.append(block.block_id)

        if not passed:
            all_passed = False
        final_status = (
            RENDER_STATUS_PLAN_ONLY
            if eff_execution_mode == "plan_only" and passed
            else ("passed" if passed else "failed")
        )
        traces.append(BlockExecutionTrace(
            block_id=block.block_id, attempts=tuple(attempts), final_status=final_status,
            final_seed=block_seed, repairs_applied=tuple(repairs_applied),
            final_metrics=last_metrics, final_route=current_route,
        ))

    dag_summary = dag.summary()
    if dag_summary["health"]["has_cycle"]:
        all_passed = False
    return traces, all_passed, dag_summary


__all__ = ["BlockExecutionTrace", "run_repair_dag_block_loop"]
