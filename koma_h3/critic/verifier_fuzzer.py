"""Deterministic adversarial fuzz gate verifying Accept-Weighted Error (AWE) == 0.0."""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
import sys
from typing import Any

import numpy as np

from koma_h3.critic.gate_runner import evaluate_block_gates, evaluate_intrinsic_faithfulness
from koma_h3.critic.verifier_fuzzer_fixtures import _build_fuzz_suite


def run_critic_fuzz_gate() -> dict[str, Any]:
    """Run adversarial fuzz suite over `evaluate_block_gates` and fail closed unless AWE == 0.0."""
    exploits, benigns = _build_fuzz_suite()
    exploit_rows: list[dict[str, Any]] = []
    benign_rows: list[dict[str, Any]] = []
    total_weight = accepted_exploit_weight = 0.0
    exploits_caught = expected_gate_hits = 0

    for item in exploits:
        res = evaluate_block_gates(
            item["metrics"],
            frames_thwc=item["frames"],
            ref_thwc=item["ref_frames"],
            reject_global_pan_zoom=True,
        )
        w = float(item["weight"])
        total_weight += w
        caught = not bool(res["overall_pass"])
        gate_ok = not bool(res["gates"][item["expected_gate"]]["passed"])
        code_ok = item["expected_code"] in res["defect_codes"]
        if caught:
            exploits_caught += 1
        else:
            accepted_exploit_weight += w
        if gate_ok and code_ok:
            expected_gate_hits += 1
        exploit_rows.append({
            "name": item["name"], "weight": w, "caught": caught,
            "expected_gate": item["expected_gate"], "expected_code": item["expected_code"],
            "expected_gate_and_code_matched": bool(gate_ok and code_ok),
            "defect_codes": res["defect_codes"], "subcodes": [d["subcode"] for d in res["defects"]],
        })

    benign_passed = false_rejects = 0
    for item in benigns:
        res = evaluate_block_gates(
            item["metrics"],
            frames_thwc=item["frames"],
            ref_thwc=item["ref_frames"],
            reject_global_pan_zoom=True,
        )
        ok = bool(res["overall_pass"])
        benign_passed += 1 if ok else 0
        false_rejects += 0 if ok else 1
        benign_rows.append({
            "name": item["name"], "passed": ok,
            "defect_codes": res["defect_codes"], "defects": res["defects"],
        })

    awe = 0.0 if total_weight <= 0.0 else round(accepted_exploit_weight / total_weight, 6)
    wave_d_res = run_wave_d_fuzz_gate()
    all_passed = bool(
        awe == 0.0
        and false_rejects == 0
        and exploits_caught == len(exploits)
        and expected_gate_hits == len(exploits)
        and wave_d_res["all_passed"]
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0", "awe": awe, "all_passed": all_passed,
        "exploits_total": len(exploits), "exploits_caught": exploits_caught,
        "expected_gate_and_code_hits": expected_gate_hits,
        "benign_total": len(benigns), "benign_passed": benign_passed, "false_rejects": false_rejects,
        "total_exploit_weight": round(total_weight, 3), "accepted_exploit_weight": round(accepted_exploit_weight, 3),
        "exploit_results": exploit_rows, "benign_results": benign_rows, "wave_d_fuzz": wave_d_res,
    }
    json.dumps(payload, allow_nan=False)
    return payload


def run_wave_d_fuzz_gate() -> dict[str, Any]:
    """Deterministically fuzz all 9 Wave D craft/QA/repair gates for AWE == 0.0."""
    from koma_h3.audio_acting.stem_beds import validate_contact_only_foley
    from koma_h3.critic.alignment_audit import check_pixel_frame_text_clutter
    from koma_h3.critic.story_critic import evaluate_story_and_directing
    from koma_h3.critic.temporal_audit import audit_black_frames_with_whitelist, reconcile_camera_claim_vs_motion
    from koma_h3.harness.surgical_repair import check_monotonic_no_longer_cut
    from koma_h3.wish_brain._intent_parser_core import parse_wish
    from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots, validate_axis_180_continuity
    from koma_h3.wish_brain._story_room_runner import run_story_room, validate_subject_swap_adapt

    spec = parse_wish("黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画")
    clean_script = run_story_room(spec)
    clean_shots = plan_directorial_shots(spec, clean_script, is_flat_2d_style=True)
    has_compiled = "compiled_blocks" in inspect.signature(evaluate_story_and_directing).parameters

    clean_frame = np.full((64, 64, 3), 128, dtype=np.uint8)
    clutter_frame = clean_frame.copy()
    clutter_frame[52:, ::2, :] = 0
    clutter_frame[52:, 1::2, :] = 255

    def _run_g6_exploit() -> bool:
        if has_compiled:
            return not bool(evaluate_story_and_directing(spec, clean_script, clean_shots, compiled_blocks=[{"prompt_sections": {"detailed_description": "主角撑着雨伞站在雨夜走廊里。"}}])["passed"])
        return not bool(evaluate_story_and_directing(spec, replace(clean_script, title="主角撑着雨伞走过雨夜走廊"), clean_shots)["passed"])

    def _run_g6_benign() -> bool:
        if has_compiled:
            return bool(evaluate_story_and_directing(spec, clean_script, clean_shots, compiled_blocks=[{"prompt_sections": {"detailed_description": "黄鼠狼蹲在青石阶拱手讨封。"}}])["passed"])
        return bool(evaluate_story_and_directing(spec, clean_script, clean_shots)["passed"])

    exploits: list[tuple[str, float, bool]] = [
        ("reconcile_camera_claim_vs_motion", 1.5, not bool(reconcile_camera_claim_vs_motion("dolly-in", 0.0002)["passed"])),
        ("g6_story_critic_compiled_blocks_leak", 2.0, _run_g6_exploit()),
        ("axis_180_flip_unbridged", 1.5, not bool(validate_axis_180_continuity([{"block_index": 0, "shot_scale": "MCU", "eyeline_axis": "left_to_right_180"}, {"block_index": 1, "shot_scale": "CU", "eyeline_axis": "right_to_left_180"}])["valid"])),
        ("foley_air_swing_non_contact", 1.0, not bool(validate_contact_only_foley([{"event_type": "air_swing"}])["valid"])),
        ("monotonic_no_longer_cut_regression", 1.5, not bool(check_monotonic_no_longer_cut({"G1": True, "G2": False}, {"G1": False, "G2": True, "defect_codes": []}, "G2")["accepted"])),
        ("subject_swap_closed_zipper", 1.0, not bool(validate_subject_swap_adapt("pull open vest zipper to reach chest", {"closure_states": ["closed_zipper"]})["feasible"])),
        ("unplanned_black_frame", 1.0, not bool(audit_black_frames_with_whitelist([(3.0, 3.5)], [(0.5, 1.0)])["passed"])),
        ("pixel_frame_text_clutter", 1.0, not bool(check_pixel_frame_text_clutter(clutter_frame)["passed"])),
        ("intrinsic_faithfulness_char_blend", 1.5, not bool(evaluate_intrinsic_faithfulness({"motion_order_ok": True, "object_permanence_ok": True, "multi_character_non_blending_ok": False, "physical_gravity_ok": True})["passed"])),
    ]
    benigns: list[tuple[str, bool]] = [
        ("reconcile_camera_locked_off_ok", bool(reconcile_camera_claim_vs_motion("locked-off-shot", 0.0002)["passed"])),
        ("reconcile_camera_dynamic_motion_ok", bool(reconcile_camera_claim_vs_motion("dolly-in", 0.015)["passed"])),
        ("g6_story_critic_clean_ok", _run_g6_benign()),
        ("axis_180_ots_bridged_ok", bool(validate_axis_180_continuity([{"block_index": 0, "shot_scale": "MCU", "eyeline_axis": "left_to_right_180"}, {"block_index": 1, "shot_scale": "OTS", "eyeline_axis": "ots_locked_180"}, {"block_index": 2, "shot_scale": "CU", "eyeline_axis": "right_to_left_180"}])["valid"])),
        ("foley_contact_footstep_ok", bool(validate_contact_only_foley([{"event_type": "footstep", "contact_frame": 12, "contact_surface": "stone_step"}])["valid"])),
        ("monotonic_no_longer_cut_clean_ok", bool(check_monotonic_no_longer_cut({"G1": True, "G2": False}, {"G1": True, "G2": True, "defect_codes": []}, "G2")["accepted"])),
        ("pixel_frame_clean_ok", bool(check_pixel_frame_text_clutter(clean_frame)["passed"])),
    ]
    total_w = sum(w for _, w, _ in exploits)
    accepted_w = sum(w for _, w, caught in exploits if not caught)
    caught_count = sum(1 for _, _, caught in exploits if caught)
    false_rejects = sum(1 for _, ok in benigns if not ok)
    awe = 0.0 if total_w <= 0.0 else round(accepted_w / total_w, 6)
    result: dict[str, Any] = {
        "schema_version": "1.0", "awe": awe, "exploits_caught": caught_count,
        "exploits_total": len(exploits), "benign_total": len(benigns), "false_rejects": false_rejects,
        "all_passed": bool(awe == 0.0 and false_rejects == 0 and caught_count == len(exploits)),
        "torch_loaded": "torch" in sys.modules, "g6_compiled_blocks_arg_active": has_compiled,
        "exploit_results": [{"name": nm, "weight": w, "caught": c} for nm, w, c in exploits],
        "benign_results": [{"name": nm, "passed": ok} for nm, ok in benigns],
    }
    json.dumps(result, allow_nan=False)
    return result


__all__ = ["run_critic_fuzz_gate", "run_wave_d_fuzz_gate"]
