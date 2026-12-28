# SPDX-License-Identifier: Apache-2.0
"""Six deterministic Phase 10 v0.6.3 narrative cinema & V-Conte koma-bench fixtures plus clean controls."""
from __future__ import annotations

from typing import Any

V063_DEFECT_CLASSES: tuple[str, ...] = (
    "talking_head_vn_streak",
    "zero_insert_mute_fail",
    "phantom_jl_cut_and_late_sfx",
    "axis_180_flip_and_angle_repeat",
    "unplanted_twist_prop",
    "loudnorm_lra_collapse",
)

__all__ = ["V063_DEFECT_CLASSES", "V063_RUNNERS"]


def _clean_narrative_shots() -> list[dict[str, Any]]:
    return [
        {"shot_id": "S01", "duration_s": 2.0, "beat_role": "hook", "coverage_role": "establishing", "shot_scale": "WS", "camera_angle": "high_34", "subject_id": "room", "observable_action": "Blinds snap open over mug", "visual_subject": "atelier desk", "speech_duration_s": 0.4, "tension": 1.0, "has_camera_move": True, "end_settle_s": 0.35, "is_hook_beat": True, "motif_state": "mug_steaming", "planted_props": ["mug", "plug"]},
        {"shot_id": "S02", "duration_s": 1.2, "beat_role": "setup", "coverage_role": "physical_insert", "shot_scale": "INSERT", "camera_angle": "top_down", "subject_id": "desk", "observable_action": "Hand taps power plug beside mug", "visual_subject": "power plug", "speech_duration_s": 0.0, "tension": 2.0, "is_new_insert": True, "glue_type": "CAUSAL_ACTION", "caused_by_shot_id": "S01", "motif_state": "mug_tapped"},
        {"shot_id": "S03", "duration_s": 2.6, "beat_role": "escalation", "coverage_role": "ots_a", "shot_scale": "OTS_A", "camera_angle": "side_left", "subject_id": "rina", "observable_action": "Rina points at export bar", "visual_subject": "rina", "speech_duration_s": 1.8, "tension": 3.5, "glue_type": "EYELINE_MATCH", "caused_by_shot_id": "S02"},
        {"shot_id": "S04", "duration_s": 1.0, "beat_role": "escalation", "coverage_role": "screen_graphic_insert", "shot_scale": "INSERT", "camera_angle": "front_flat", "subject_id": "monitor", "observable_action": "Progress bar freezes at 98%", "visual_subject": "monitor", "speech_duration_s": 0.0, "tension": 5.0, "is_new_insert": True, "glue_type": "AUDIO_BRIDGE", "caused_by_shot_id": "S03"},
        {"shot_id": "S05", "duration_s": 0.9, "beat_role": "turn", "coverage_role": "reaction_silent", "shot_scale": "CU", "camera_angle": "three_quarter_r", "subject_id": "rina", "observable_action": "Rina jaw drops and blinks", "visual_subject": "rina face", "speech_duration_s": 0.0, "tension": 7.5, "glue_type": "CAUSAL_ACTION", "caused_by_shot_id": "S04", "motif_state": "mug_cold"},
        {"shot_id": "S06", "duration_s": 3.2, "beat_role": "payoff", "coverage_role": "ots_b", "shot_scale": "OTS_B", "camera_angle": "side_right", "subject_id": "sora", "observable_action": "Sora holds up unplugged cord over mug", "visual_subject": "sora", "speech_duration_s": 1.6, "tension": 9.0, "glue_type": "MOTION_GRAPHIC_MATCH", "caused_by_shot_id": "S05", "payoff_props": ["mug", "plug"]},
    ]


def _case_talking_head_vn_streak() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.narrative_causality import audit_narrative_causality_and_grammar

    bad_shots = [
        {"shot_id": f"S0{i + 1}", "duration_s": 2.0, "beat_role": ("hook" if i == 0 else ("turn" if i == 4 else "setup")), "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "eye_front", "subject_id": "rina", "observable_action": "talks", "visual_subject": "rina", "speech_duration_s": 1.7, "tension": float(i + 1), "is_hook_beat": i == 0, "glue_type": ("" if i == 0 else "AUDIO_BRIDGE"), "caused_by_shot_id": ("S01" if i == 2 else ""), "motif_state": f"m{i % 3}"}
        for i in range(6)
    ]
    b = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": bad_shots})
    c = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": _clean_narrative_shots()})
    return (
        {"defect_class": "talking_head_vn_streak", "detected": (not b["passed"]) and ("talking_head_streak_exceeded" in b["defects"]) and ("same_position_jump_cut" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "talking_head_vn_streak", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_zero_insert_mute_fail() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.narrative_causality import audit_narrative_causality_and_grammar

    bad = [
        {"shot_id": "S01", "duration_s": 1.8, "beat_role": "hook", "coverage_role": "dialogue_frontal", "shot_scale": "WS", "camera_angle": "front", "subject_id": "a", "observable_action": "", "visual_subject": "", "speech_duration_s": 1.6, "tension": 1.0, "is_hook_beat": True, "motif_state": "s0"},
        {"shot_id": "S02", "duration_s": 2.6, "beat_role": "setup", "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "left", "subject_id": "b", "observable_action": "talks", "visual_subject": "b", "speech_duration_s": 2.2, "tension": 2.0, "glue_type": "AUDIO_BRIDGE", "motif_state": "s1"},
        {"shot_id": "S03", "duration_s": 1.2, "beat_role": "escalation", "coverage_role": "action", "shot_scale": "FS", "camera_angle": "right", "subject_id": "a", "observable_action": "steps", "visual_subject": "a", "speech_duration_s": 1.0, "tension": 3.0, "glue_type": "CAUSAL_ACTION", "motif_state": "s2"},
        {"shot_id": "S04", "duration_s": 3.0, "beat_role": "escalation", "coverage_role": "dialogue_frontal", "shot_scale": "MCU", "camera_angle": "front", "subject_id": "b", "observable_action": "gestures", "visual_subject": "b", "speech_duration_s": 2.6, "tension": 4.0, "glue_type": "AUDIO_BRIDGE"},
        {"shot_id": "S05", "duration_s": 1.4, "beat_role": "turn", "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "side", "subject_id": "a", "observable_action": "freezes", "visual_subject": "a", "speech_duration_s": 1.1, "tension": 6.0, "glue_type": "AUDIO_BRIDGE"},
        {"shot_id": "S06", "duration_s": 2.8, "beat_role": "payoff", "coverage_role": "action", "shot_scale": "CU", "camera_angle": "high", "subject_id": "b", "observable_action": "sighs", "visual_subject": "b", "speech_duration_s": 2.0, "tension": 7.0, "glue_type": "CAUSAL_ACTION"},
    ]
    b = audit_narrative_causality_and_grammar({"structure_kind": "kishotenketsu", "primary_motif_id": "mug", "shots": bad})
    c = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": _clean_narrative_shots()})
    return (
        {"defect_class": "zero_insert_mute_fail", "detected": (not b["passed"]) and ("insufficient_insert_and_coverage_ratio" in b["defects"]) and ("mute_test_exposition_only" in b["defects"]) and ("missing_causal_triad" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "zero_insert_mute_fail", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_phantom_jl_cut_and_late_sfx() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.qa.vconte_animatic_gate import audit_real_audio_bridges_and_causality

    bad_mix = {
        "jl_bridges": [{"cut_index": 0, "cut_time_s": 4.0, "bridge_kind": "l_cut", "offset_s": 0.2}],
        "dialogue_spans_s": [[1.0, 3.8], [4.3, 6.0]],
        "foley_cues": [{"label": "plug_click", "start_s": 4.5, "end_s": 4.8}],
    }
    b = audit_real_audio_bridges_and_causality(
        bad_mix, [4.0, 8.0],
        dialogue_events=[{"start_s": 4.1, "end_s": 4.9, "triggered_by_foley_id": "plug_click", "speaker_id": "rina"}],
    )
    clean_mix = {
        "jl_bridges": [{"cut_index": 0, "cut_time_s": 4.0, "bridge_kind": "l_cut", "offset_s": 0.2}],
        "dialogue_spans_s": [[3.6, 4.4]],
        "foley_cues": [{"label": "plug_click", "start_s": 3.9, "end_s": 4.2}],
    }
    c = audit_real_audio_bridges_and_causality(
        clean_mix, [4.0, 8.0],
        dialogue_events=[{"start_s": 4.1, "end_s": 4.9, "triggered_by_foley_id": "plug_click", "speaker_id": "rina"}],
    )
    return (
        {"defect_class": "phantom_jl_cut_and_late_sfx", "detected": (not b["passed"]) and ("phantom_jl_bridge_zero_overlap" in b["defects"]) and ("sfx_after_reaction_causal_inversion" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "phantom_jl_cut_and_late_sfx", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_axis_180_flip_and_angle_repeat() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.continuity.spatial_stage_contract import audit_spatial_stage_and_180_axis

    fp = {
        "stage_id": "atelier", "width_m": 6.0, "depth_m": 5.0,
        "actors": [{"actor_id": "A", "xy": [1.5, 2.5]}, {"actor_id": "B", "xy": [4.5, 2.5]}],
        "lights": [{"light_id": "window", "xy": [0.5, 2.5], "is_practical": True}],
        "anchor_views": [
            {"anchor_id": "a_wide", "view_kind": "wide"},
            {"anchor_id": "a_ots_a", "view_kind": "ots_a"},
            {"anchor_id": "a_ots_b", "view_kind": "ots_b"},
            {"anchor_id": "a_ins", "view_kind": "detail_insert"},
        ],
        "axis_pair": ["A", "B"], "is_dialogue_stage": True,
    }
    bad_sts = [
        {"shot_id": "S01", "cam_xy": [3.0, 0.5], "target_xy": [3.0, 2.5], "shot_scale": "MS", "subject_id": "A", "stage_anchor_id": "a_wide", "declared_light_side": "screen_left"},
        {"shot_id": "S02", "cam_xy": [3.2, 0.5], "target_xy": [3.0, 2.5], "shot_scale": "MS", "subject_id": "A", "stage_anchor_id": "a_ots_a"},
        {"shot_id": "S03", "cam_xy": [3.0, 4.5], "target_xy": [3.0, 2.5], "shot_scale": "OTS_B", "subject_id": "B", "stage_anchor_id": "a_ots_b"},
    ]
    clean_sts = [
        {"shot_id": "S01", "cam_xy": [3.0, 0.5], "target_xy": [3.0, 2.5], "shot_scale": "WS", "subject_id": "A", "stage_anchor_id": "a_wide", "screen_slots": {"A": "L", "B": "R"}, "eyelines": {"A": "right", "B": "left"}, "declared_light_side": "screen_left"},
        {"shot_id": "S02", "cam_xy": [4.8, 0.8], "target_xy": [3.0, 2.5], "shot_scale": "OTS_A", "subject_id": "A", "stage_anchor_id": "a_ots_a"},
        {"shot_id": "S03", "cam_xy": [1.2, 0.8], "target_xy": [3.0, 2.5], "shot_scale": "OTS_B", "subject_id": "B", "stage_anchor_id": "a_ots_b"},
    ]
    b = audit_spatial_stage_and_180_axis(fp, bad_sts)
    c = audit_spatial_stage_and_180_axis(fp, clean_sts)
    return (
        {"defect_class": "axis_180_flip_and_angle_repeat", "detected": (not b["passed"]) and ("unmotivated_180_axis_crossing" in b["defects"]) and ("camera_angle_delta_under_30_deg" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "axis_180_flip_and_angle_repeat", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_unplanted_twist_prop() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.design.narrative_causality import audit_narrative_causality_and_grammar

    bad = _clean_narrative_shots()
    bad[0] = {**bad[0], "planted_props": ["mug"]}  # omit "plug"
    b = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": bad})
    c = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": _clean_narrative_shots()})
    return (
        {"defect_class": "unplanted_twist_prop", "detected": (not b["passed"]) and ("unplanted_payoff_prop" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "unplanted_twist_prop", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


def _case_loudnorm_lra_collapse() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.qa.vconte_animatic_gate import audit_post_mix_loudness

    b = audit_post_mix_loudness({"output_lra": "4.90", "output_tp": "-3.56", "normalization_type": "dynamic"}, quiet_ratio=0.51)
    c = audit_post_mix_loudness({"output_lra": "9.40", "output_tp": "-2.60", "normalization_type": "linear"}, quiet_ratio=0.28)
    return (
        {"defect_class": "loudnorm_lra_collapse", "detected": (not b["passed"]) and ("post_mix_lra_collapsed" in b["defects"]) and ("post_mix_dynamic_loudnorm_non_linear" in b["defects"]) and ("post_mix_quiet_ratio_exceeded" in b["defects"]), "defects": list(b["defects"])},
        {"defect_class": "loudnorm_lra_collapse", "passed": bool(c["passed"]), "defects": list(c["defects"])},
    )


V063_RUNNERS = (
    _case_talking_head_vn_streak,
    _case_zero_insert_mute_fail,
    _case_phantom_jl_cut_and_late_sfx,
    _case_axis_180_flip_and_angle_repeat,
    _case_unplanted_twist_prop,
    _case_loudnorm_lra_collapse,
)
