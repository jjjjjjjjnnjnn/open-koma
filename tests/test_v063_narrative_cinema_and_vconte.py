# SPDX-License-Identifier: Apache-2.0
"""Phase 10 v0.6.3 tests: narrative causality, 2D 180-axis stage, V-Conte gate, graphic inserts, and atelier regression."""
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

from koma_h3.v3.audio.comedy_mix_spec import (
    FoleyMassCueSpec,
    JlCutBridgeSpec,
    build_comedy_audio_mix_plan,
    synthesize_bgm_ducking_envelope,
    validate_comedy_audio_mix_plan,
)
from koma_h3.v3.continuity import (
    ActorPlacement2D,
    CameraStation2D,
    LightPlacement2D,
    StageAnchorView,
    StageFloorplan2D,
    audit_spatial_stage_and_180_axis,
    render_floorplan_180_svg,
)
from koma_h3.v3.design import (
    NarrativeShotSpec,
    NarrativeStructureSpec,
    audit_narrative_causality_and_grammar,
)
from koma_h3.v3.design._pixel_common import antialias_diagonal_edges_rgb
from koma_h3.v3.nle_jianying import build_jianying_draft_spec
from koma_h3.v3.qa import (
    audit_post_mix_loudness,
    audit_production_bundle_preflight,
    audit_real_audio_bridges_and_causality,
    audit_vconte_pre_gpu_gate,
)
from koma_h3.v3.satsuei import (
    render_clock_countdown_frames,
    render_monitor_alert_frames,
    render_phone_notification_frames,
)


def _clean_shots() -> list[dict[str, object]]:
    return [
        {"shot_id": "S01", "duration_s": 2.0, "beat_role": "hook", "coverage_role": "establishing", "shot_scale": "WS", "camera_angle": "high_34", "subject_id": "room", "observable_action": "Blinds snap open over steaming mug", "visual_subject": "atelier desk", "speech_duration_s": 0.4, "tension": 1.0, "has_camera_move": True, "end_settle_s": 0.35, "is_hook_beat": True, "motif_state": "mug_steaming", "planted_props": ["mug", "plug"]},
        {"shot_id": "S02", "duration_s": 1.2, "beat_role": "setup", "coverage_role": "physical_insert", "shot_scale": "INSERT", "camera_angle": "top_down", "subject_id": "desk", "observable_action": "Hand brushes power plug beside mug", "visual_subject": "power plug", "speech_duration_s": 0.0, "tension": 2.2, "is_new_insert": True, "glue_type": "CAUSAL_ACTION", "caused_by_shot_id": "S01", "motif_state": "mug_tapped"},
        {"shot_id": "S03", "duration_s": 2.6, "beat_role": "escalation", "coverage_role": "ots_a", "shot_scale": "OTS_A", "camera_angle": "side_left", "subject_id": "rina", "observable_action": "Rina points at export progress bar", "visual_subject": "rina", "speech_duration_s": 1.8, "tension": 3.5, "glue_type": "EYELINE_MATCH", "caused_by_shot_id": "S02"},
        {"shot_id": "S04", "duration_s": 1.0, "beat_role": "escalation", "coverage_role": "screen_graphic_insert", "shot_scale": "INSERT", "camera_angle": "front_flat", "subject_id": "monitor", "observable_action": "Export bar stalls at 98%", "visual_subject": "monitor", "speech_duration_s": 0.0, "tension": 5.5, "is_new_insert": True, "glue_type": "AUDIO_BRIDGE", "caused_by_shot_id": "S03"},
        {"shot_id": "S05", "duration_s": 0.9, "beat_role": "turn", "coverage_role": "reaction_silent", "shot_scale": "CU", "camera_angle": "three_quarter_r", "subject_id": "rina", "observable_action": "Rina freezes in disbelief", "visual_subject": "rina face", "speech_duration_s": 0.0, "tension": 7.5, "glue_type": "CAUSAL_ACTION", "caused_by_shot_id": "S04", "motif_state": "mug_cold"},
        {"shot_id": "S06", "duration_s": 3.2, "beat_role": "payoff", "coverage_role": "ots_b", "shot_scale": "OTS_B", "camera_angle": "side_right", "subject_id": "sora", "observable_action": "Sora lifts unplugged cord above mug", "visual_subject": "sora", "speech_duration_s": 1.6, "tension": 9.2, "glue_type": "MOTION_GRAPHIC_MATCH", "caused_by_shot_id": "S05", "payoff_props": ["mug", "plug"]},
    ]


def _clean_stage() -> tuple[StageFloorplan2D, list[CameraStation2D]]:
    fp = StageFloorplan2D(
        stage_id="sunlit_atelier", width_m=6.0, depth_m=5.0,
        actors=(ActorPlacement2D("rina", (1.5, 2.5)), ActorPlacement2D("sora", (4.5, 2.5))),
        lights=(LightPlacement2D("west_window", (0.4, 2.5), is_practical=True),),
        anchor_views=(
            StageAnchorView("a_wide", "wide"), StageAnchorView("a_ots_a", "ots_a"),
            StageAnchorView("a_ots_b", "ots_b"), StageAnchorView("a_ins", "detail_insert"),
        ),
        axis_pair=("rina", "sora"), is_dialogue_stage=True,
    )
    sts = [
        CameraStation2D("S01", (3.0, 0.5), (3.0, 2.5), shot_scale="WS", subject_id="room", stage_anchor_id="a_wide", screen_slots={"rina": "L", "sora": "R"}, eyelines={"rina": "right", "sora": "left"}, declared_light_side="screen_left"),
        CameraStation2D("S02", (4.8, 0.9), (3.0, 2.5), shot_scale="OTS_A", subject_id="rina", stage_anchor_id="a_ots_a"),
        CameraStation2D("S03", (1.2, 0.9), (3.0, 2.5), shot_scale="OTS_B", subject_id="sora", stage_anchor_id="a_ots_b", axis_crossing_motivation=""),
    ]
    return fp, sts


def _clean_vconte_manifest() -> dict[str, object]:
    fp, sts = _clean_stage()
    cuts = [2.0, 3.2, 5.8, 6.8, 7.7]
    amx = {
        "cut_times_s": cuts,
        "jl_bridges": [{"cut_index": 0, "cut_time_s": 2.0, "bridge_kind": "j_cut", "offset_s": 0.2}],
        "dialogue_spans_s": [[1.7, 2.3], [2.9, 3.5], [5.5, 6.1]],
        "foley_cues": [{"label": "plug_click", "start_s": 6.6, "end_s": 7.0}],
    }
    return {
        "narrative_structure": {"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": _clean_shots()},
        "spatial_stage": {"floorplan": fp.to_dict(), "stations": [s.to_dict() for s in sts]},
        "audio_mix_plan": amx,
        "cut_times_s": cuts,
        "dialogue_events": [{"start_s": 6.75, "end_s": 7.4, "triggered_by_foley_id": "plug_click", "speaker_id": "sora"}],
        "loudnorm_report": {"output_lra": "9.20", "output_tp": "-2.50", "normalization_type": "linear"},
        "quiet_ratio": 0.28,
        "director_signoff": {
            "mute_pass_ok": True, "eyes_closed_pass_ok": True,
            "neighbor_stitch_ok": True, "first_time_viewer_ok": True,
            "animatic_preview_ref": "animatic_v1.mp4",
        },
    }


class TestPhase10NarrativeAndSpatial(unittest.TestCase):
    def test_narrative_causality_clean_and_all_defects(self) -> None:
        clean = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": _clean_shots()})
        self.assertTrue(clean["passed"], clean)

        # Hook latency, flat tension, static motif, dialogue density, recognition floor, settle hold, metronome, unglued.
        bad = [
            {"shot_id": "B1", "duration_s": 4.0, "beat_role": "setup", "coverage_role": "establishing", "shot_scale": "WS", "camera_angle": "front", "subject_id": "a", "observable_action": "sits", "visual_subject": "a", "speech_duration_s": 3.5, "tension": 5.0, "has_camera_move": True, "end_settle_s": 0.05, "motif_state": "one"},
            {"shot_id": "B2", "duration_s": 4.0, "beat_role": "setup", "coverage_role": "establishing", "shot_scale": "WS", "camera_angle": "front", "subject_id": "a", "observable_action": "sits", "visual_subject": "a", "speech_duration_s": 3.5, "tension": 4.0, "motif_state": "one", "glue_type": ""},
            {"shot_id": "B3", "duration_s": 4.0, "beat_role": "turn", "coverage_role": "reaction_silent", "shot_scale": "CU", "camera_angle": "side", "subject_id": "a", "observable_action": "blinks", "visual_subject": "a", "speech_duration_s": 3.5, "tension": 3.0, "motif_state": "one", "glue_type": ""},
            {"shot_id": "B4", "duration_s": 0.4, "beat_role": "payoff", "coverage_role": "reaction_silent", "shot_scale": "CU", "camera_angle": "high", "subject_id": "a", "observable_action": "smiles", "visual_subject": "a", "speech_duration_s": 0.0, "tension": 3.0, "payoff_props": ["key"], "glue_type": "CAUSAL_ACTION"},
        ]
        rep = audit_narrative_causality_and_grammar({"structure_kind": "kishotenketsu", "primary_motif_id": "lamp", "shots": bad})
        self.assertFalse(rep["passed"])
        for code in (
            "hook_latency_exceeded", "flat_or_inverted_tension_arc", "unplanted_payoff_prop",
            "visual_motif_static", "dialogue_density_too_high", "missing_causal_triad",
            "same_position_jump_cut", "unglued_cut_boundary", "recognition_floor_violation",
            "missing_camera_settle_hold",
        ):
            self.assertIn(code, rep["defects"], rep["defects"])

        # Explicit metronome_rhythm check (4 equal-duration shots, CV=0.0, run=4).
        met = [
            {"shot_id": f"M{i}", "duration_s": 2.0, "beat_role": ("hook" if i == 0 else ("turn" if i == 3 else "setup")), "coverage_role": ("physical_insert" if i % 2 else "establishing"), "shot_scale": ("INSERT" if i % 2 else "WS"), "camera_angle": f"a{i}", "subject_id": f"sub{i}", "observable_action": "moves", "visual_subject": "obj", "tension": float(i + 1), "is_hook_beat": i == 0, "glue_type": ("" if i == 0 else "CAUSAL_ACTION"), "caused_by_shot_id": ("M0" if i == 2 else ""), "motif_state": f"st{i}"}
            for i in range(4)
        ]
        met_rep = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "primary_motif_id": "m", "shots": met})
        self.assertIn("metronome_rhythm", met_rep["defects"])

        # Whitespace/case normalization catches duplicate IDs; blackout doesn't dilute STR-04 or reset CAM-02.
        ws_shots = [
            {"shot_id": " S01 ", "duration_s": 2.0, "beat_role": "hook", "coverage_role": " dialogue_frontal ", "shot_scale": "ms", "camera_angle": "Front", "subject_id": " A ", "observable_action": "talks", "visual_subject": "a", "speech_duration_s": 1.8, "tension": 1.0, "is_hook_beat": True},
            {"shot_id": "S01", "duration_s": 2.0, "beat_role": "setup", "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "front", "subject_id": "a", "observable_action": "talks", "visual_subject": "a", "speech_duration_s": 1.8, "tension": 5.0, "glue_type": "AUDIO_BRIDGE"},
            {"shot_id": "BLK", "duration_s": 6.0, "beat_role": "blackout", "coverage_role": "blackout", "shot_scale": "BLACKOUT", "camera_angle": "none", "is_blackout": True, "glue_type": "INTENTIONAL_SHOCK"},
            {"shot_id": "S03", "duration_s": 2.0, "beat_role": "turn", "coverage_role": "dialogue_frontal", "shot_scale": "MCU", "camera_angle": "side", "subject_id": "b", "observable_action": "talks", "visual_subject": "b", "speech_duration_s": 1.8, "tension": 4.0, "glue_type": "AUDIO_BRIDGE"},
        ]
        ws_rep = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "shots": ws_shots})
        for code in ("duplicate_shot_id", "talking_head_streak_exceeded", "dialogue_density_too_high", "flat_or_inverted_tension_arc"):
            self.assertIn(code, ws_rep["defects"], ws_rep["defects"])
        self.assertGreater(ws_rep["dialogue_ratio"], 0.85)
        with self.assertRaises(ValueError):
            NarrativeShotSpec("bad_settle", 1.0, has_camera_move=True, end_settle_s=1.5)

        # Static gag contrast allowed once, rejected on second consecutive pair.
        sg = _clean_shots()
        sg[1] = {**sg[1], "subject_id": "rina", "shot_scale": "MS", "camera_angle": "front", "coverage_role": "action"}
        sg[2] = {**sg[2], "subject_id": "rina", "shot_scale": "MS", "camera_angle": "front", "intent": "static_gag_contrast"}
        sg_rep = audit_narrative_causality_and_grammar({"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": sg})
        self.assertNotIn("same_position_jump_cut", sg_rep["defects"])
        self.assertIn("static_gag_contrast_used", sg_rep["warnings"])

        # Strict bool/NaN rejections.
        with self.assertRaises(ValueError):
            NarrativeShotSpec("x", True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            NarrativeStructureSpec("invalid_kind", ())

    def test_spatial_stage_axis_light_eyeline_and_svg(self) -> None:
        fp, sts = _clean_stage()
        ok = audit_spatial_stage_and_180_axis(fp, sts)
        self.assertTrue(ok["passed"], ok)
        svg = render_floorplan_180_svg(fp, sts)
        self.assertIn("<svg", svg)
        self.assertIn("sunlit_atelier", svg)
        self.assertIn("S01", svg)

        # Motivated crossing passes; unmotivated crossing + light flip + screen slot + incomplete pack + unbound anchor fail.
        mot = [sts[0], CameraStation2D("S02", (3.0, 4.5), (3.0, 2.5), shot_scale="WS", subject_id="rina", stage_anchor_id="a_wide", axis_crossing_motivation="camera_move")]
        self.assertTrue(audit_spatial_stage_and_180_axis(fp, mot)["passed"])

        bad_fp = StageFloorplan2D("bad", 6.0, 5.0, fp.actors, fp.lights, (StageAnchorView("w", "wide"),), ("rina", "sora"), True)
        bad_sts = [
            CameraStation2D("S01", (3.0, 0.5), (3.0, 2.5), shot_scale="MS", subject_id="rina", stage_anchor_id="w", screen_slots={"rina": "R"}, eyelines={"rina": "right"}, declared_light_side="screen_right"),
            CameraStation2D("S02", (3.1, 0.5), (3.0, 2.5), shot_scale="MS", subject_id="rina", stage_anchor_id="missing"),
            CameraStation2D("S03", (3.0, 4.5), (3.0, 2.5), shot_scale="OTS_B", subject_id="sora", stage_anchor_id="w"),
        ]
        br = audit_spatial_stage_and_180_axis(bad_fp, bad_sts)
        self.assertFalse(br["passed"])
        for code in (
            "stage_anchor_pack_incomplete", "unbound_stage_anchor", "screen_side_geometry_mismatch",
            "practical_light_side_flip_mismatch", "camera_angle_delta_under_30_deg", "unmotivated_180_axis_crossing",
            "eyeline_direction_mismatch",
        ):
            self.assertIn(code, br["defects"], br["defects"])

        # Round-1 HIGH/BLOCKER/NIT regressions: empty/malformed dicts raise ValueError (no KeyError/AttributeError).
        for bad_fp, bad_s in (({}, [{"shot_id": "s", "cam_xy": [0, 0], "target_xy": [0, 1]}]), (fp.to_dict(), [{}]), (fp.to_dict(), [{"shot_id": "s", "cam_xy": [1, 1], "target_xy": [1, 1], "eyelines": {"rina": "invalid"}}])):
            with self.assertRaises(ValueError):
                audit_spatial_stage_and_180_axis(bad_fp, bad_s)
        # Degenerate cam==target, A==B, neutral_bridge on CU, C/center bypass, multiple practical lights, svg_size < 120.
        deg_fp = StageFloorplan2D("deg", 6.0, 5.0, (ActorPlacement2D("rina", (3.0, 2.5)), ActorPlacement2D("sora", (3.0, 2.5))), (LightPlacement2D("l1", (0.5, 2.5)), LightPlacement2D("l2", (5.5, 2.5))), fp.anchor_views, ("rina", "sora"), True)
        deg_sts = [
            CameraStation2D("D1", (3.0, 0.5), (3.0, 2.5), shot_scale="WS", subject_id="rina", stage_anchor_id="a_wide", screen_slots={"rina": "L"}, declared_light_side="center"),
            CameraStation2D("D2", (3.0, 2.5), (3.0, 2.5), shot_scale="WS", subject_id="rina", stage_anchor_id="a_wide"),
        ]
        deg_r = audit_spatial_stage_and_180_axis(deg_fp, deg_sts)
        for code in ("degenerate_axis_pair", "degenerate_camera_station", "screen_side_geometry_mismatch", "practical_light_side_flip_mismatch"):
            self.assertIn(code, deg_r["defects"], deg_r["defects"])
        nb_cu = [sts[0], CameraStation2D("CU_FLIP", (3.0, 4.5), (3.0, 2.5), shot_scale="CU", subject_id="rina", stage_anchor_id="a_ots_a", axis_crossing_motivation="neutral_bridge")]
        self.assertIn("unmotivated_180_axis_crossing", audit_spatial_stage_and_180_axis(fp, nb_cu)["defects"])
        with self.assertRaises(ValueError):
            render_floorplan_180_svg(fp, sts, svg_size=64)
        # new_scene clears prior eyeline state so same-side direction after cut is not falsely paired.
        ns_sts = [
            CameraStation2D("N1", (3.0, 0.5), (3.0, 2.5), shot_scale="WS", subject_id="rina", stage_anchor_id="a_wide", eyelines={"rina": "right"}),
            CameraStation2D("N2", (3.0, 4.5), (3.0, 2.5), shot_scale="WS", subject_id="sora", stage_anchor_id="a_wide", axis_crossing_motivation="new_scene", eyelines={"sora": "right"}),
        ]
        self.assertNotIn("eyeline_direction_mismatch", audit_spatial_stage_and_180_axis(fp, ns_sts)["defects"])


class TestPhase10VConteForensicRegression(unittest.TestCase):
    def test_atelier_demo_inline_forensic_regression_is_rejected(self) -> None:
        """Inline snapshot of after-hours-atelier-demo's exact structural defects (zero user-home paths)."""
        atelier_shots = [
            {"shot_id": "S01", "duration_s": 2.0, "beat_role": "hook", "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "eye_front", "subject_id": "rina", "observable_action": "opens blinds", "visual_subject": "rina", "speech_duration_s": 1.75, "tension": 1.5, "is_hook_beat": True, "motif_state": "mug_warm"},
            {"shot_id": "S02", "duration_s": 3.0, "beat_role": "setup", "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "front_34", "subject_id": "sora", "observable_action": "taps mug", "visual_subject": "sora", "speech_duration_s": 2.45, "tension": 2.0, "glue_type": "AUDIO_BRIDGE"},
            {"shot_id": "S03", "duration_s": 1.75, "beat_role": "escalation", "coverage_role": "dialogue_frontal", "shot_scale": "MCU", "camera_angle": "eye_front", "subject_id": "rina", "observable_action": "gestures", "visual_subject": "rina", "speech_duration_s": 1.5, "tension": 3.0, "glue_type": "AUDIO_BRIDGE"},
            {"shot_id": "S04", "duration_s": 1.25, "beat_role": "escalation", "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "front", "subject_id": "sora", "observable_action": "reacts to chime", "visual_subject": "sora", "speech_duration_s": 1.05, "tension": 4.0, "glue_type": "AUDIO_BRIDGE"},
            {"shot_id": "S05", "duration_s": 3.75, "beat_role": "escalation", "coverage_role": "dialogue_frontal", "shot_scale": "CU", "camera_angle": "eye_front", "subject_id": "rina", "observable_action": "dismay freeze", "visual_subject": "rina", "speech_duration_s": 1.65, "tension": 5.5, "glue_type": "AUDIO_BRIDGE", "caused_by_shot_id": "S04", "motif_state": "mug_cold"},
            {"shot_id": "S06", "duration_s": 2.0, "beat_role": "escalation", "coverage_role": "dialogue_frontal", "shot_scale": "MCU", "camera_angle": "eye_front", "subject_id": "sora", "observable_action": "whispers", "visual_subject": "sora", "speech_duration_s": 1.75, "tension": 6.5, "glue_type": "AUDIO_BRIDGE"},
            {"shot_id": "S07", "duration_s": 1.0, "beat_role": "turn", "coverage_role": "blackout", "shot_scale": "BLACKOUT", "camera_angle": "none", "is_blackout": True, "tension": 8.0, "glue_type": "INTENTIONAL_SHOCK"},
            {"shot_id": "S08", "duration_s": 4.0, "beat_role": "escalation", "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "eye_front", "subject_id": "rina", "observable_action": "slumps by cold mug", "visual_subject": "rina", "speech_duration_s": 1.9, "tension": 7.0, "glue_type": "INTENTIONAL_SHOCK"},
            {"shot_id": "S09", "duration_s": 2.75, "beat_role": "escalation", "coverage_role": "dialogue_frontal", "shot_scale": "MCU", "camera_angle": "front_34", "subject_id": "sora", "observable_action": "leans in", "visual_subject": "sora", "speech_duration_s": 2.1, "tension": 7.8, "glue_type": "AUDIO_BRIDGE"},
            {"shot_id": "S10", "duration_s": 2.5, "beat_role": "climax", "coverage_role": "dialogue_frontal", "shot_scale": "MS", "camera_angle": "eye_front", "subject_id": "sora", "observable_action": "dangles plug", "visual_subject": "sora", "speech_duration_s": 1.95, "tension": 8.5, "glue_type": "CAUSAL_ACTION"},
            {"shot_id": "S11", "duration_s": 6.0, "beat_role": "payoff", "coverage_role": "dialogue_frontal", "shot_scale": "WS", "camera_angle": "front", "subject_id": "rina", "observable_action": "laughs", "visual_subject": "rina", "speech_duration_s": 2.0, "tension": 9.0, "glue_type": "AUDIO_BRIDGE", "motif_state": "mug_midnight"},
        ]
        fp, sts = _clean_stage()
        bad_sts = [sts[0], CameraStation2D("S07", (3.0, 4.6), (3.0, 2.5), shot_scale="WS", subject_id="rina", stage_anchor_id="a_wide")]
        # Exact atelier audio_mix_plan excerpt: L-cut at 13.75 with zero crossing dialogue span & late foley.
        atelier_mix = {
            "cut_times_s": [2.0, 5.0, 6.75, 8.0, 11.75, 13.75, 14.75, 18.75, 21.5, 24.0],
            "jl_bridges": [{"cut_index": 5, "cut_time_s": 13.75, "bridge_kind": "l_cut", "offset_s": 0.15, "label": "s06_whisper_into_blackout"}],
            "dialogue_spans_s": [[0.15, 1.9], [2.25, 4.7], [5.1, 6.6], [6.83, 7.88], [8.25, 9.9], [11.9, 13.65], [15.3, 17.2], [19.05, 21.15], [21.68, 23.63], [24.45, 26.45]],
            "foley_cues": [{"label": "plug_pull_click_s07", "start_s": 13.75, "end_s": 14.13}, {"label": "power_down_whoosh_s07", "start_s": 13.85, "end_s": 14.53}],
        }
        vconte = {
            "narrative_structure": {"structure_kind": "furi_ochi", "primary_motif_id": "mug", "shots": atelier_shots},
            "spatial_stage": {"floorplan": fp.to_dict(), "stations": [s.to_dict() for s in bad_sts]},
            "audio_mix_plan": atelier_mix,
            "dialogue_events": [{"start_s": 12.9, "end_s": 13.65, "triggered_by_foley_id": "plug_pull_click_s07", "speaker_id": "rina"}],
            "loudnorm_report": {"output_lra": "4.90", "output_tp": "-3.56", "normalization_type": "dynamic"},
            "quiet_ratio": 0.51,
            "director_signoff": {"mute_pass_ok": False, "eyes_closed_pass_ok": False, "neighbor_stitch_ok": False, "first_time_viewer_ok": False, "animatic_preview_ref": ""},
        }
        rep = audit_vconte_pre_gpu_gate(vconte)
        self.assertFalse(rep["passed"])
        for code in (
            "talking_head_streak_exceeded",
            "insufficient_insert_and_coverage_ratio",
            "phantom_jl_bridge_zero_overlap",
            "insufficient_real_jl_bridge_ratio",
            "sfx_after_reaction_causal_inversion",
            "unmotivated_180_axis_crossing",
            "post_mix_lra_collapsed",
            "post_mix_dynamic_loudnorm_non_linear",
            "post_mix_quiet_ratio_exceeded",
            "vconte_signoff_incomplete:mute_pass_ok",
        ):
            self.assertIn(code, rep["defects"], rep["defects"])

        # Closed-mouth desync: both non-empty adjacent_shots and empty adjacent_shots fallthrough.
        dm = audit_real_audio_bridges_and_causality(
            {"jl_bridges": [], "dialogue_spans_s": [[1.8, 2.2]]}, [2.0],
            dialogue_events=[{"start_s": 1.8, "end_s": 2.2, "speaker_id": "rina", "adjacent_shots": [{"speaker_id": "rina", "start_s": 2.0, "end_s": 4.0, "on_screen_mouth_closed": True}]}],
        )
        self.assertIn("jl_cut_visible_closed_mouth_desync", dm["defects"])
        dm2 = audit_real_audio_bridges_and_causality(
            {"jl_bridges": [{"cut_index": 0, "cut_time_s": 9.9}], "dialogue_spans_s": [[0.0, 20.0]]}, [2.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            dialogue_events=[{"start_s": 1.8, "end_s": 2.2, "speaker_id": "rina", "adjacent_shots": [], "on_screen_mouth_closed": True, "triggered_by_foley_id": "missing_sfx"}],
        )
        for code in ("invalid_cut_times", "jl_bridge_unanchored", "insufficient_real_jl_bridge_ratio", "unknown_trigger_foley_id", "jl_cut_visible_closed_mouth_desync"):
            self.assertIn(code, dm2["defects"], dm2["defects"])
        # Missing normalization_type & true peak violation fail closed.
        lr = audit_post_mix_loudness({"output_lra": "9.0", "output_tp": "-0.5"})
        self.assertIn("post_mix_dynamic_loudnorm_non_linear", lr["defects"])
        self.assertIn("post_mix_true_peak_exceeded", lr["defects"])
        # Narrative cut mismatch inside vconte_gate.
        bad_nc = _clean_vconte_manifest()
        bad_nc["cut_times_s"] = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertIn("vconte_narrative_cut_mismatch", audit_vconte_pre_gpu_gate(bad_nc)["defects"])

        # Clean manifest passes.
        self.assertTrue(audit_vconte_pre_gpu_gate(_clean_vconte_manifest())["passed"])


class TestPhase10InsertsMixJianyingAndCLI(unittest.TestCase):
    def test_graphic_inserts_move_and_diagonal_aa(self) -> None:
        import numpy as np
        for fn in (render_clock_countdown_frames, render_monitor_alert_frames, render_phone_notification_frames):
            frames = fn(width=256, height=144, num_frames=12, hold_on=2)
            self.assertEqual(len(frames), 12)
            self.assertEqual(frames[0].shape, (144, 256, 3))
            self.assertEqual(frames[0].dtype, np.uint8)
            self.assertGreater(float(np.mean(np.abs(frames[-1].astype(np.float32) - frames[0].astype(np.float32)))), 0.5)
        err_frames = render_monitor_alert_frames(width=256, height=144, num_frames=8, mode="alert_error")
        self.assertEqual(len(err_frames), 8)
        # Diagonal AA reduces staircase contrast on a 45-degree edge; uint8 matches float32 without wraparound.
        diag = np.zeros((32, 32, 3), dtype=np.float32)
        yy, xx = np.indices((32, 32))
        diag[yy > xx] = 240.0
        smoothed = antialias_diagonal_edges_rgb(diag)
        smoothed_u8 = antialias_diagonal_edges_rgb(diag.astype(np.uint8))
        self.assertGreater(float(np.mean(np.abs(smoothed - diag))), 0.1)
        self.assertTrue(np.allclose(smoothed, smoothed_u8, atol=1e-4))
        with self.assertRaises(ValueError):
            antialias_diagonal_edges_rgb(diag, protect_mask=np.zeros((8, 8), dtype=np.float32))
        # Graphic insert CJK priority, cards str rejection, num_frames==hold_on animation, seed/size validation.
        from koma_h3.v3.satsuei import graphic_insert_v3 as gi
        self.assertEqual(len(render_clock_countdown_frames(width=128, height=96, num_frames=2, hold_on=2)), 2)
        f2 = render_clock_countdown_frames(width=128, height=96, num_frames=2, hold_on=2)
        self.assertGreater(float(np.mean(np.abs(f2[1].astype(np.float32) - f2[0].astype(np.float32)))), 0.1)
        with self.assertRaises(ValueError):
            render_phone_notification_frames(width=128, height=96, num_frames=6, cards="AB")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_clock_countdown_frames(width=128, height=96, num_frames=6, seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_monitor_alert_frames(width=5000, height=96, num_frames=6)
        self.assertTrue(callable(gi._load_font))

    def test_comedy_mix_strict_bridge_causality_and_jianying_clip_audio_offset(self) -> None:
        tl = {"timeline": [{"id": "S1", "duration_s": 3.0}, {"id": "S2", "duration_s": 3.0}]}
        plan = build_comedy_audio_mix_plan(
            tl,
            jl_bridges=[JlCutBridgeSpec(0, bridge_kind="j_cut", offset_s=0.25)],
            foley_cues=[FoleyMassCueSpec("tap", 2.0, 2.3, triggers_dialogue_index=0)],
            dialogue_spans_s=[[1.0, 1.8]],
            tail_fade_s=0.8,
        )
        self.assertTrue(plan["loudnorm_two_pass_linear"])
        self.assertFalse(plan["validation"]["passed"])
        self.assertIn("sfx_after_reaction_causal_inversion", plan["validation"]["defects"])
        self.assertIn("phantom_jl_bridge_no_crossing_span", plan["validation"]["warnings"])
        strict_val = validate_comedy_audio_mix_plan(plan, enforce_jl_bridge_crossing=True, require_jl_bridge_ratio=0.5)
        self.assertIn("phantom_jl_bridge_no_crossing_span", strict_val["defects"])
        self.assertIn("insufficient_real_jl_bridge_ratio", strict_val["defects"])

        # Pre-lap ducking dips below 1.0 around cut_time_s - offset_s; ultra-low sr r==1 works cleanly.
        good = build_comedy_audio_mix_plan(tl, jl_bridges=[JlCutBridgeSpec(0, bridge_kind="j_cut", offset_s=0.25)], dialogue_spans_s=[[2.6, 3.4]], tail_fade_s=0.8)
        env = synthesize_bgm_ducking_envelope(good, sr=1000)["envelope"]
        self.assertLess(float(env[2850]), 0.8)
        self.assertIn("envelope", synthesize_bgm_ducking_envelope(good, sr=16))
        non_lin = validate_comedy_audio_mix_plan({**good, "loudnorm_two_pass_linear": False})
        self.assertIn("loudnorm_two_pass_linear_required", non_lin["defects"])

        # JianYing non-dialogue clip_audio honors audio_in_offset_ms / audio_out_tail_ms and skips offset past timeline end.
        jy = build_jianying_draft_spec({"fps": 24, "total_frames": 48, "shots": [{"shot_id": "s0", "frame_count": 24, "audio_path": "a.wav", "audio_out_tail_ms": 250}, {"shot_id": "s1", "frame_count": 24, "audio_path": "b.wav", "audio_in_offset_ms": -250}, {"shot_id": "s2", "frame_count": 12, "audio_path": "c.wav", "audio_in_offset_ms": 5000}]})
        a_segs = jy["tracks"]["audio_track"]
        self.assertEqual(len(a_segs), 2)
        self.assertGreater(a_segs[0]["duration_us"], 1_000_000)
        self.assertLess(a_segs[1]["start_us"], 1_000_000)

    def test_preflight_strict_cinema_and_qa_cli(self) -> None:
        base_bundle = {
            "timeline": [{"id": "S1", "duration_s": 2.0, "origin": "local", "backend_id": "wan22_ti2v_5b", "render_source": "video_diffusion", "used_fallback": False}],
            "continuity_ledger": {"floorplans": [{"room_id": "r1", "light_side": "screen-left", "axis_direction": "LEFT->RIGHT"}], "props": [], "banned_refs": []},
            "audio_mix_plan": build_comedy_audio_mix_plan([{"id": "S1", "duration_s": 2.0}], has_bgm_bed=False, tail_fade_s=0.6),
        }
        r_miss = audit_production_bundle_preflight(base_bundle, strict_cinema=True)
        self.assertFalse(r_miss["passed"])
        self.assertIn("bundle_missing_cinema_section:narrative_structure", r_miss["defects"])
        self.assertIn("bundle_missing_cinema_section:spatial_stage", r_miss["defects"])
        self.assertIn("bundle_missing_cinema_section:vconte_gate", r_miss["defects"])

        qa_py = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "clean.json"
            p_bad = Path(td) / "bad.json"
            p_ok.write_text(json.dumps({"vconte_gate": _clean_vconte_manifest()}, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            bad_m = _clean_vconte_manifest()
            bad_m["loudnorm_report"] = {"output_lra": "4.0", "output_tp": "-1.0", "normalization_type": "dynamic"}
            p_bad.write_text(json.dumps({"vconte_gate": bad_m}, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

            ok_p = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--cinema-narrative", str(p_ok), "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(ok_p.returncode, 0, ok_p.stdout + ok_p.stderr)
            self.assertTrue(json.loads(ok_p.stdout)["passed"])

            bad_p = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--cinema-narrative", str(p_bad), "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(bad_p.returncode, 1)
            self.assertFalse(json.loads(bad_p.stdout)["passed"])

            # Unknown key, null section, sibling merge (vconte_gate + loudnorm_report), and KeyError-free {} spatial_stage.
            p_sib = Path(td) / "sib.json"
            p_sib.write_text(json.dumps({"vconte_gate": _clean_vconte_manifest(), "loudnorm_report": {"output_lra": "3.0", "output_tp": "-0.5", "normalization_type": "dynamic"}, "bogus": 1, "story_arc": None}, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            sib_r = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--cinema-narrative", str(p_sib), "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(sib_r.returncode, 1)
            sib_j = json.loads(sib_r.stdout)["checks"][0]
            self.assertIn("cinema_unknown_key:bogus", sib_j["errors"])
            self.assertIn("cinema_null_section:story_arc", sib_j["errors"])
            self.assertIn("cinema:post_mix_lra_collapsed", sib_j["errors"])
            self.assertIn("loudnorm_report", sib_j["sections_run"])

            # --audio-mix --strict-cinema rejects phantom J/L bridge; strict_cinema bundle enforces crossing & vconte cuts.
            p_amx = Path(td) / "amx.json"
            amx_ph = build_comedy_audio_mix_plan([{"id": "S1", "duration_s": 3.0}, {"id": "S2", "duration_s": 3.0}], jl_bridges=[JlCutBridgeSpec(0, bridge_kind="j_cut", offset_s=0.2)], dialogue_spans_s=[[0.2, 1.0]], tail_fade_s=0.6)
            p_amx.write_text(json.dumps(amx_ph, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            amx_r = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--audio-mix", str(p_amx), "--strict-cinema", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(amx_r.returncode, 1)
            self.assertIn("audio_mix:phantom_jl_bridge_no_crossing_span", json.loads(amx_r.stdout)["checks"][0]["errors"])

            # strict_cinema bundle catches phantom J/L bridge & vconte cut mismatch & KeyError-free empty spatial_stage.
            sc_bad = {
                "timeline": [{"id": "S1", "duration_s": 3.0, "origin": "local", "backend_id": "wan22_ti2v_5b", "render_source": "video_diffusion", "used_fallback": False}, {"id": "S2", "duration_s": 3.0, "origin": "local", "backend_id": "wan22_ti2v_5b", "render_source": "video_diffusion", "used_fallback": False}],
                "continuity_ledger": base_bundle["continuity_ledger"],
                "audio_mix_plan": amx_ph,
                "spatial_stage": {"floorplan": {}, "stations": [{}]},
                "vconte_gate": _clean_vconte_manifest(),
            }
            sc_rep = audit_production_bundle_preflight(sc_bad, strict_cinema=True)
            self.assertIn("phantom_jl_bridge_no_crossing_span", sc_rep["defects"])
            self.assertIn("spatial_stage_validation_error", sc_rep["defects"])
            self.assertIn("bundle_vconte_cut_mismatch", sc_rep["defects"])

    def test_zero_heavy_top_level_imports_phase10(self) -> None:
        banned = {"torch", "cv2", "numpy", "scipy", "PIL", "onnxruntime"}
        for rel in (
            "koma_h3/v3/design/narrative_causality.py",
            "koma_h3/v3/continuity/spatial_stage_contract.py",
            "koma_h3/v3/qa/vconte_animatic_gate.py",
            "koma_h3/v3/satsuei/graphic_insert_v3.py",
            "benchmarks/koma_bench/v063_cinema_fixtures.py",
        ):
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


if __name__ == "__main__":
    unittest.main()
