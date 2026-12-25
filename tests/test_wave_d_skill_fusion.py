"""Comprehensive Wave D native skill-fusion contract & offline integration tests."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import unittest
from unittest import mock
import urllib.request

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.audio_acting.acting_router import VoiceCastSpec, route_acting_audio
from koma_h3.audio_acting.prosody_audit import (
    assert_audio_stream_present,
    check_ending_form_parity,
    check_spoken_syllable_budget,
    compute_adaptive_silence_threshold,
    tag_sound_source_prior,
)
from koma_h3.audio_acting.stem_beds import (
    apply_ma_silence_pockets,
    build_four_bed_manifest,
    validate_contact_only_foley,
    verify_frozen_stem_immutability,
)
from koma_h3.audio_acting.voice_caster import build_casting_variants
from koma_h3.critic.gate_runner import evaluate_gate_status_strict, evaluate_intrinsic_faithfulness
from koma_h3.critic.thresholds import AN_SOFT_METRICS, AP_HARD_GATES
from koma_h3.critic.alignment_audit import check_pixel_frame_text_clutter
from koma_h3.critic.temporal_audit import audit_black_frames_with_whitelist, reconcile_camera_claim_vs_motion
from koma_h3.critic.story_critic import compute_scope_digest
from koma_h3.harness.anytime_director import (
    UCB1DirectionSelector,
    record_reflection_delta_credit,
)
from koma_h3.harness.surgical_repair import (
    DefectTrace,
    check_monotonic_no_longer_cut,
    select_risk_segment_first,
)
from koma_h3.models._lora_turnaround_audit import audit_turnaround_sheet_set
from koma_h3.reverse._probe_commands import build_whitelist_scrub_cmd
from koma_h3.reverse._probe_evidence import evaluate_provenance_evidence, scan_media_bytes_for_hidden_metadata
from koma_h3.reverse._probe_render import render_layered_video_md_bundle
from koma_h3.timing.timeline_ledger import compute_timeline_duration_ledger
from koma_h3.runtime.code_render_spec import (
    compile_code_render_spec,
    compile_frame_rhythm_table,
    route_code_render_stack,
    verify_seam_vector_ledger,
)
from koma_h3.runtime._fx_packaging_contrast import (
    PackagingOverlayItem,
    PackagingTimelineSpec,
    validate_packaging_readability,
)
from koma_h3.runtime.native_av_ops import (
    MultiShotNarrativeRoPE,
    WindowPromptSpanPlanner,
)
from koma_h3.runtime.native_engine import NativeFilmEngine
from koma_h3.wish_brain._acting_grammar_data import VISIBLE_MICRO_ACTING_MAP
from koma_h3.wish_brain._acting_grammar_ops import (
    audit_no_abstract_emotion_labels,
    build_colored_ink_lineart_directive,
    build_lighting_and_trait_lock_directive,
)
from koma_h3.wish_brain.cast_world_vault import (
    CastWorldVault,
    TurnaroundSheetSpec,
    validate_turnaround_sheet,
)
from koma_h3.wish_brain._concept_engine import generate_divergent_concepts
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._director_ir_dialects import compile_block_prompt_dialect, group_generation_units
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._motion_lexicon_core import suggest_audio_cut_binding
from koma_h3.wish_brain._motion_lexicon_data import MURCH_CUT_PRIORITIES
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots, validate_axis_180_continuity
from koma_h3.wish_brain._shot_director_types import FLAT_2D_UNSAFE_MOVES, ActorBlockingBox
from koma_h3.wish_brain._story_room_runner import (
    audit_chinese_spoken_craft,
    run_story_room,
    validate_keep_yours_separation,
    validate_subject_swap_adapt,
)

_NON_RAIN_WISHES = (
    "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
    "打工人摸鱼反差五星角色前瞻，快节奏搞笑",
    "傲娇黑猫娘举着麦克风贴脸互动，竖屏治愈",
)
_RAIN_LEAK_RE = re.compile(r"雨夜|雨伞|撑伞|走廊|umbrella|corridor|cool[-_\s]*cyan", re.IGNORECASE)
_SOUNDSCAPE_LEAK_RE = re.compile(r"dbfs|dbtp|true-peak|target\s+voice\s+level|\bgasp\b", re.IGNORECASE)


def _strict_json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


class TestWaveDSkillFusion(unittest.TestCase):
    def test_hd1_zero_p0_leaks_and_legacy_compat(self) -> None:
        vault = CastWorldVault(seed_defaults=True)

        # Non-demo/non-rain IDs must NOT silently inject rain_station_demo.
        no_rain_anchors = vault.resolve_cast(["weasel_custom"], include_worlds=True)
        self.assertFalse(any(a.anchor_id == "rain_station_demo" for a in no_rain_anchors))

        # Empty cast list must NOT inject rain_station_demo.
        self.assertEqual(vault.resolve_cast([], include_worlds=True), [])

        # No silent rain_station_demo fallback even for *_demo IDs unless explicitly requested.
        demo_anchors = vault.resolve_cast(["akira_demo"], include_worlds=True)
        self.assertFalse(any(a.anchor_id == "rain_station_demo" for a in demo_anchors))
        explicit_world = vault.resolve_cast(["akira_demo", "rain_station_demo"], include_worlds=True)
        self.assertTrue(any(a.anchor_id == "rain_station_demo" for a in explicit_world))
        explicit_fb = vault.resolve_cast(["weasel_custom"], include_worlds=True, fallback_world_id="rain_station_demo")
        self.assertTrue(any(a.anchor_id == "rain_station_demo" for a in explicit_fb))

        # Neutral lighting directive has zero cool-cyan default; legacy_cool_cyan=True preserves it.
        neutral_lock = build_lighting_and_trait_lock_directive()
        self.assertNotIn("cool-cyan", neutral_lock["lighting_lock"].lower())
        self.assertNotIn("fluorescent", neutral_lock["lighting_lock"].lower())
        legacy_lock = build_lighting_and_trait_lock_directive(legacy_cool_cyan=True)
        self.assertIn("cool-cyan", legacy_lock["lighting_lock"].lower())

        # Default voice casting variants omit rain-night station copy.
        cast = VoiceCastSpec(name="Hero", speaker_label="S1")
        variants = build_casting_variants("先别动。", cast, k=3)
        joined_v = " ".join(f"{v.instruct_zh} {v.style_note}" for v in variants)
        self.assertNotIn("晚自习雨夜", joined_v)
        self.assertNotIn("雨夜站台", joined_v)

        # Cast alias boundaries prevent false substring matches ("明天", "render") while keeping standalone names.
        self.assertEqual(
            parse_wish("加班到凌晨三点老板发消息说早点睡，明天早上九点改完十版PPT，荒诞喜剧").cast_ids,
            (),
        )
        self.assertEqual(parse_wish("world render contest anime short").cast_ids, ())
        self.assertEqual(
            parse_wish("做一个32秒抖音爆款校园悬疑短片，明和莲对话").cast_ids,
            ("akira_demo", "ren_demo"),
        )

        for wish in _NON_RAIN_WISHES:
            spec = parse_wish(wish)
            self.assertEqual(spec.cast_ids, (), f"Unexpected default cast_ids for non-rain wish: {spec.cast_ids}")
            self.assertEqual(vault.resolve_cast(spec.cast_ids, include_worlds=True), [])
            div = generate_divergent_concepts(spec, k=5)
            div_blob = _strict_json(div.to_dict())
            self.assertIsNone(_RAIN_LEAK_RE.search(div_blob), f"Rain/cyan leak in concept_divergent for {wish}")

            ir = compile_director_ir(spec, div.winner, offline_story=True)
            for blk in ir.blocks:
                sc_text = blk.prompt_sections.overall_soundscape
                self.assertIsNone(_SOUNDSCAPE_LEAK_RE.search(sc_text), f"Soundscape leak: {sc_text}")
                self.assertIsNone(_RAIN_LEAK_RE.search(blk.prompt_sections.retention_analysis))
                self.assertIsNone(_RAIN_LEAK_RE.search(blk.prompt_sections.subject_definitions))
                self.assertIsNone(_RAIN_LEAK_RE.search(blk.prompt_sections.summary))
                self.assertIsNone(_RAIN_LEAK_RE.search(blk.prompt_sections.detailed_description))
                self.assertTrue(
                    "(S1)" in blk.prompt_sections.detailed_description
                    or "(S2)" in blk.prompt_sections.detailed_description
                    or "S1" in blk.prompt_sections.subject_definitions
                )

            # G6 must also catch weather boilerplate & speech leaks injected inside compiled_blocks.
            from koma_h3.critic.story_critic import evaluate_story_and_directing
            from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots
            from koma_h3.wish_brain._story_room_runner import run_story_room

            ss = run_story_room(spec)
            sds = plan_directorial_shots(spec, ss)
            poison_blocks = [{
                "prompt_sections": {
                    "subject_definitions": "wet rainy station umbrella",
                    "overall_soundscape": "target voice level -19 dBFS with crisp gasp",
                }
            }]
            poison_g6 = evaluate_story_and_directing(spec, ss, sds, compiled_blocks=poison_blocks)
            self.assertFalse(poison_g6["sub_gates"]["wish_fidelity"]["passed"])
            self.assertTrue(poison_g6["diagnostics"]["soundscape_speech_leak"]["detected"])

    def test_hd2_native_anti_slop_turnaround_spoken_code_and_packaging(self) -> None:
        # Turnaround sheet spec & multi-record audit.
        ts = TurnaroundSheetSpec()
        self.assertTrue(validate_turnaround_sheet(ts)["valid"])
        bad_ts = TurnaroundSheetSpec(views=("front",), neutral_studio_light=False)
        self.assertFalse(validate_turnaround_sheet(bad_ts)["valid"])

        full_records = [
            {
                "view": vw,
                "expressions": ["neutral", "smile", "angry"],
                "neutral_studio_light": True,
                "thumbnail_legibility": {"1x": True, "2x": True, "3x": True},
            }
            for vw in ("front", "three_quarter", "side_profile", "back")
        ]
        self.assertTrue(audit_turnaround_sheet_set(full_records)["valid"])
        bad_records = [{"view": "front", "expression": "neutral", "neutral_studio_light": False}]
        self.assertFalse(audit_turnaround_sheet_set(bad_records)["valid"])

        # Keep vs Yours separation.
        self.assertTrue(validate_keep_yours_separation({"pixels": "orig.mp4"}, {"concept": "new_story"})["valid"])
        self.assertFalse(validate_keep_yours_separation({"pixels": "orig.mp4"}, {"pixels": "orig.mp4"})["valid"])

        # Chinese spoken craft audit + protected_lines allowlist.
        slop_zh = "大家好欢迎来到今天。是A不是B。是C不是D。是E不是F。"
        bad_zh = audit_chinese_spoken_craft(slop_zh)
        self.assertFalse(bad_zh["passed"])
        self.assertGreater(bad_zh["shi_bushi_count"], 2)
        self.assertTrue(bad_zh["announcer_hits"])
        allowed_zh = audit_chinese_spoken_craft("大家好欢迎来到今天。", protected_lines=["大家好欢迎来到今天。"])
        self.assertGreaterEqual(allowed_zh["protected_skipped"], 1)

        # Abstract emotion labels & colored-ink lineart directive.
        self.assertIn("happy", VISIBLE_MICRO_ACTING_MAP)
        self.assertFalse(audit_no_abstract_emotion_labels("She looks very happy and shocked")["passed"])
        self.assertTrue(audit_no_abstract_emotion_labels("Outer eye corners crinkle with quiet exhale")["passed"])
        lineart = build_colored_ink_lineart_directive(brows_over_bangs=True)
        self.assertIn("#2A2320", lineart)
        self.assertIn("brows_over_bangs", lineart)
        self.assertIn("forbid pure #000000", lineart.lower())

        # Code render spec + @N frame rhythm table + stack router + seam vector ledger.
        cr_spec = compile_code_render_spec(title="chart", duration_s=2.0, fps=24, bpm=120.0)
        self.assertEqual(cr_spec["render_domain"], "code_render_isolated")
        rhythm = compile_frame_rhythm_table(
            [{"label": "card_in", "onset_s": 0.5, "settle_s": 0.9, "hold_s": 1.4, "exit_s": 1.8}],
            fps=24,
        )
        self.assertEqual(rhythm[0]["onset_frame"], 12)
        self.assertEqual(rhythm[0]["onset_tag"], "@12")
        routed = route_code_render_stack(["particles", "3d"])
        self.assertEqual(routed["stack"], "three_js")
        self.assertFalse(routed["commercial_seat_lock_in"])
        self.assertTrue(
            verify_seam_vector_ledger([{"out_vector": [1.0, 0.0], "in_vector": [0.98, 0.1]}])["valid"]
        )
        self.assertFalse(
            verify_seam_vector_ledger([{"out_vector": [1.0, 0.0], "in_vector": [-1.0, 0.0]}])["valid"]
        )

        # Packaging overlay isolation, duration floor, and white-flash opaque stage guard.
        good_pkg = PackagingTimelineSpec(
            items=(PackagingOverlayItem("s1", "短字幕", 0.0, 1.2, bg_luma_0_255=40.0),),
            opaque_stage_hex="#111318",
            total_duration_s=4.0,
        )
        self.assertTrue(validate_packaging_readability(good_pkg)["valid"])
        bad_pkg = PackagingTimelineSpec(
            items=(
                PackagingOverlayItem(
                    "s2",
                    "这是一条非常非常长的字幕需要更多停留时间",
                    0.0,
                    0.4,
                    bg_luma_0_255=235.0,
                    has_backing_plate=False,
                    overlaps_face_bbox=True,
                    prompt_isolated=False,
                ),
            ),
            opaque_stage_hex="#FFFFFF",
            total_duration_s=4.0,
        )
        self.assertFalse(validate_packaging_readability(bad_pkg)["valid"])

    def test_hd3_forged_defects_caught_zero_false_positives(self) -> None:
        # 1. Camera claim vs measured motion.
        cam_fail = reconcile_camera_claim_vs_motion("dolly-in", 0.0005)
        self.assertFalse(cam_fail["passed"])
        self.assertEqual(cam_fail["defect_code"], "dead_freeze_motion")
        self.assertTrue(reconcile_camera_claim_vs_motion("locked-off-shot", 0.0005)["passed"])
        self.assertTrue(reconcile_camera_claim_vs_motion("dolly-in", 0.012)["passed"])

        # 2. Subject swap feasibility validator.
        z_bad = validate_subject_swap_adapt("pull open vest zipper to reach chest", {"closure_states": ["closed_zipper"]})
        self.assertFalse(z_bad["feasible"])
        self.assertTrue(z_bad["adapted_action"])
        p_bad = validate_subject_swap_adapt("put hands inside pocket", {"missing_parts": ["pocket"]})
        self.assertFalse(p_bad["feasible"])
        m_bad = validate_subject_swap_adapt("coat flowing gently in breeze", {"material": "heavy_metal"})
        self.assertFalse(m_bad["feasible"])
        ok_swap = validate_subject_swap_adapt(
            "raise right hand beside collar",
            {"parts": ["collar", "sleeves"], "material": "cotton"},
        )
        self.assertTrue(ok_swap["feasible"])

        # 3. 180-degree axis continuity + ActorBlockingBox.
        box = ActorBlockingBox(actor_id="a1", bbox_norm=(0.1, 0.2, 0.4, 0.8), screen_side="left", facing="right")
        self.assertEqual(box.actor_id, "a1")
        unbridged = [
            {"block_index": 0, "shot_scale": "MCU", "eyeline_axis": "left_to_right_180"},
            {"block_index": 1, "shot_scale": "CU", "eyeline_axis": "right_to_left_180"},
        ]
        self.assertFalse(validate_axis_180_continuity(unbridged)["valid"])
        bridged = [
            {"block_index": 0, "shot_scale": "MCU", "eyeline_axis": "left_to_right_180"},
            {"block_index": 1, "shot_scale": "OTS", "eyeline_axis": "ots_locked_180"},
            {"block_index": 2, "shot_scale": "CU", "eyeline_axis": "right_to_left_180"},
        ]
        self.assertTrue(validate_axis_180_continuity(bridged)["valid"])

        # 4. Contact-only foley validation.
        bad_foley = validate_contact_only_foley([
            {"event_type": "air_swing"},
            {"event_type": "subtitle_popup"},
            {"event_type": "footstep"},  # missing contact_frame & contact_surface
        ])
        self.assertFalse(bad_foley["valid"])
        self.assertEqual(bad_foley["rejected_count"], 3)
        ok_foley = validate_contact_only_foley([
            {"event_type": "footstep", "contact_frame": 14, "contact_surface": "stone_step"}
        ])
        self.assertTrue(ok_foley["valid"])

        # 5. Flat-2D safe camera remap.
        spec = parse_wish(_NON_RAIN_WISHES[0])
        script = run_story_room(spec)
        flat_shots = plan_directorial_shots(spec, script, is_flat_2d_style=True)
        for shot in flat_shots:
            self.assertNotIn(shot.camera_move_slug, FLAT_2D_UNSAFE_MOVES)

        # 6. Hidden metadata byte scan + whitelist scrub command.
        dirty = b"\x00\x00\x00\x01\x06x264 DSE aigc Label=1 gpmd"
        scan = scan_media_bytes_for_hidden_metadata(dirty)
        self.assertTrue(scan["x264_sei_detected"])
        self.assertTrue(scan["aac_dse_detected"])
        self.assertTrue(scan["aigc_marker_detected"])
        self.assertTrue(scan["gb45438_label_1_detected"])
        self.assertTrue(scan["gpmd_detected"])
        clean_scan = scan_media_bytes_for_hidden_metadata(b"plain clean media bytes")
        self.assertFalse(clean_scan["has_hidden_metadata"])
        self.assertEqual(clean_scan["markers_found"], [])

        scrub_cmd = build_whitelist_scrub_cmd("in.mp4", "out.mp4")
        self.assertIn("-map_metadata", scrub_cmd)
        self.assertIn("-1", scrub_cmd)
        self.assertIn("0:v:0", scrub_cmd)
        self.assertIn("0:a:0?", scrub_cmd)

        # 7. Monotonic repair gate (no-longer-cut).
        self.assertFalse(
            check_monotonic_no_longer_cut(
                {"G1": True, "G2": False},
                {"G1": False, "G2": True, "defect_codes": []},
                "G2",
            )["accepted"]
        )
        self.assertTrue(
            check_monotonic_no_longer_cut(
                {"G1": True, "G2": False},
                {"G1": True, "G2": True, "defect_codes": []},
                "G2",
            )["accepted"]
        )

        # 8. Black-frame whitelist & pixel text-clutter check.
        self.assertTrue(audit_black_frames_with_whitelist([(1.0, 1.4)], [(1.0, 1.5)])["passed"])
        self.assertFalse(audit_black_frames_with_whitelist([(3.0, 3.4)], [(1.0, 1.5)])["passed"])
        flat_img = np.full((64, 64, 3), 128, dtype=np.uint8)
        self.assertTrue(check_pixel_frame_text_clutter(flat_img)["passed"])
        striped = flat_img.copy()
        striped[52:, ::2, :] = 0
        striped[52:, 1::2, :] = 255
        self.assertFalse(check_pixel_frame_text_clutter(striped)["passed"])

    def test_hd4_layered_videomd_and_provenance(self) -> None:
        raw_probe = {
            "source_label": "study_clip",
            "metadata": {
                "duration": 24.0,
                "fps": 30.0,
                "width": 1280,
                "height": 720,
                "has_audio": True,
                "transcoded_hints": ["Wxmm_"],
            },
            "shots": [
                {"index": i + 1, "start": i * 2.0, "end": (i + 1) * 2.0, "duration": 2.0, "made_class": "ai_video"}
                for i in range(12)
            ],
            "audio": {
                "mean_volume_db": -18.5,
                "max_volume_db": -2.4,
                "silences": [{"start": 1.0, "end": 1.5, "duration": 0.5}],
            },
            "assets": [
                {"label": "desk_photo", "kind": "screen_capture", "requires_original_pixels": True},
                {"label": "hero_ref", "kind": "ai_video"},
            ],
            "verbose_raw_dump": ["x" * 1000 for _ in range(100)],
        }
        raw_bytes = len(json.dumps(raw_probe, ensure_ascii=False).encode("utf-8"))
        with tempfile.TemporaryDirectory(prefix="koma_vmd_") as td:
            bundle = render_layered_video_md_bundle(raw_probe, out_dir=td)
            expected_keys = {
                "VIDEO.md",
                "video/timeline.md",
                "video/cast.md",
                "video/rhythm.md",
                "video/sound.md",
                "video/packaging.md",
                "video/remake.md",
            }
            self.assertEqual(set(bundle.keys()), expected_keys)
            for rel, txt in bundle.items():
                self.assertTrue(txt.strip())
                self.assertNotIn("\r", txt)
                self.assertTrue((Path(td) / rel).is_file())
            overview_bytes = len(bundle["VIDEO.md"].encode("utf-8"))
            self.assertLessEqual(overview_bytes, raw_bytes * 0.15)

        prov = evaluate_provenance_evidence({
            "transcoded_hints": ["Wxmm_"],
            "shot_count": 1,
            "raw_ai_confidence": 0.96,
            "assets": [
                {"label": "ui_cap", "kind": "screen_capture"},
                {"label": "char_ref", "kind": "reference"},
            ],
        })
        self.assertFalse(prov["sensor_noise_evidence_valid"])
        self.assertTrue(prov["single_shot_cap_applied"])
        self.assertLessEqual(prov["ai_confidence_capped"], 0.70)
        self.assertIn(prov["evidence_confidence"], ("high", "medium", "low", "unknown"))
        self.assertEqual(prov["real_materials_required"], ["ui_cap"])
        self.assertEqual(prov["ai_reference_assets"], ["char_ref"])

    def test_layers_2_to_5_integrations_and_zero_network_guard(self) -> None:
        spec = parse_wish(_NON_RAIN_WISHES[0])
        div = generate_divergent_concepts(spec, k=5)
        ir = compile_director_ir(spec, div.winner, offline_story=True)

        # 4 prompt dialects.
        d_h3 = compile_block_prompt_dialect(ir.blocks[0], dialect="minimax_h3")
        d_wan = compile_block_prompt_dialect(ir.blocks[0], dialect="wan22_apache")
        d_seed = compile_block_prompt_dialect(ir.blocks[0], dialect="seedance_style")
        d_kling = compile_block_prompt_dialect(ir.blocks[0], dialect="kling_style")
        self.assertIn("never", d_h3["prompt"].lower())
        self.assertLessEqual(d_wan["word_count"], 100)
        self.assertNotIn("<d>", d_wan["prompt"])
        self.assertNotIn("overall_soundscape", d_wan["prompt"].lower())
        self.assertIn("positive_only_clean", d_seed)
        self.assertIn("Shot 1", d_kling["prompt"])
        self.assertIn("@", d_kling["prompt"])

        # Seedance linter flags negative phrasing ("don't" / "no change") in lighting continuity.
        from dataclasses import replace

        neg_block = replace(
            ir.blocks[0],
            consistency_locks={**ir.blocks[0].consistency_locks, "lighting_lock": "Don't turn head, no change in outfit."},
        )
        d_seed_bad = compile_block_prompt_dialect(neg_block, dialect="seedance_style")
        self.assertFalse(d_seed_bad["positive_only_clean"])
        self.assertTrue(d_seed_bad["warnings"])

        # Generation unit grouping.
        units = group_generation_units(ir.blocks)
        self.assertTrue(units[0]["unit_id"].startswith("G"))
        self.assertIn("first_frame_prompt", units[0])
        self.assertIn("motion_delta_prompt", units[0])
        self.assertTrue(units[0]["packaging_excluded"])

        # Murch cut priorities & audio cut binding.
        self.assertEqual(MURCH_CUT_PRIORITIES[0], "emotion")
        self.assertIn("audio_cut_mode", suggest_audio_cut_binding("whip-pan"))

        # ActingRouteDecision voice_binding_token & jl_cut_schedule.
        route = route_acting_audio(
            "排好队。",
            voice_binding_token="@VoiceS1",
            jl_cut_schedule={"prelap_ms": 180, "overhang_ms": 90},
        )
        self.assertEqual(route.voice_binding_token, "@VoiceS1")
        self.assertEqual(route.jl_cut_schedule["prelap_ms"], 180)

        # Four-bed stem manifest + immutability + Ma silence pockets.
        sr = 16000
        stereo = np.full((sr, 2), 0.25, dtype=np.float32)
        m1 = build_four_bed_manifest(dx=stereo, mx=stereo, fx_base=stereo, fx_additions=stereo, amx=stereo)
        m2 = build_four_bed_manifest(dx=stereo * 0.5, mx=stereo, fx_base=stereo, fx_additions=stereo, amx=stereo)
        m_mut = build_four_bed_manifest(dx=stereo, mx=stereo * 0.5, fx_base=stereo, fx_additions=stereo, amx=stereo)
        self.assertTrue(verify_frozen_stem_immutability(m1, m2)["immutable"])
        self.assertFalse(verify_frozen_stem_immutability(m1, m_mut)["immutable"])

        carved, pocket_info = apply_ma_silence_pockets(stereo, sr, [(0.3, 0.7)], fade_ms=15.0, floor_db=-72.0)
        self.assertEqual(pocket_info["pockets_applied"], 1)
        mid_rms = float(np.sqrt(np.mean(np.square(carved[int(0.4 * sr) : int(0.6 * sr)]))))
        orig_rms = float(np.sqrt(np.mean(np.square(stereo[int(0.4 * sr) : int(0.6 * sr)]))))
        drop_db = 20.0 * math.log10(max(1e-9, mid_rms) / orig_rms)
        self.assertLessEqual(drop_db, -30.0)

        # Prosody/audio utilities.
        self.assertIsInstance(compute_adaptive_silence_threshold(-42.0, margin_db=2.0), float)
        self.assertFalse(check_spoken_syllable_budget("今天天气真不错啊我们去吃面吧", 1.0, "zh")["within_budget"])
        self.assertFalse(check_ending_form_parity("这是真的吗？", "statement")["parity_ok"])
        self.assertFalse(assert_audio_stream_present({"has_audio": False})["ok"])
        self.assertIn("prior_tag", tag_sound_source_prior({"music_ratio": 0.9, "has_singing": True}))

        # Timeline duration ledger (overlap shortens vs additive preserves).
        ov_led = compute_timeline_duration_ledger([3.0, 4.0], [{"kind": "overlap_transition", "duration_s": 0.5}])
        add_led = compute_timeline_duration_ledger([3.0, 4.0], [{"kind": "additive_overlay", "duration_s": 0.5}])
        self.assertAlmostEqual(ov_led["effective_duration_s"], 6.5, places=3)
        self.assertAlmostEqual(add_led["effective_duration_s"], 7.0, places=3)

        # MultiShotNarrativeRoPE & WindowPromptSpanPlanner.
        nrope = MultiShotNarrativeRoPE.compute_narrative_rope_schedule([48, 60, 48])
        self.assertEqual(nrope["shot_count"], 3)
        win = WindowPromptSpanPlanner.build_temporal_prompt_windows([
            {"prompt": "shot 1", "frame_count": 48},
            {"prompt": "shot 2", "frame_count": 60},
        ])
        self.assertEqual(win["window_count"], 2)

        # Strict AP/AN gates, intrinsic faithfulness, scope digest, risk selection, UCB1, credit.
        self.assertTrue(len(AP_HARD_GATES) >= 5)
        self.assertTrue(len(AN_SOFT_METRICS) >= 4)
        strict_nr = evaluate_gate_status_strict({"G1_identity": True}, technical_decode_ok=True)
        self.assertEqual(strict_nr["overall_status"], "NOT_RUN")
        self.assertFalse(strict_nr["overall_pass"])
        intr = evaluate_intrinsic_faithfulness({
            "motion_order_ok": True,
            "object_permanence_ok": True,
            "multi_character_non_blending_ok": False,
            "physical_gravity_ok": True,
        })
        self.assertFalse(intr["passed"])
        self.assertIn("multi_character_blend", intr["defect_codes"])
        self.assertEqual(compute_scope_digest({"b": 2, "a": 1}), compute_scope_digest({"a": 1, "b": 2}))
        dt = DefectTrace("double_climax", "G6", "double_climax", "high", "climax", 2, 1, "dup", evidence_rationale="2 peaks")
        self.assertEqual(dt.to_dict()["evidence_rationale"], "2 peaks")
        self.assertEqual(select_risk_segment_first([{"role": "setup"}, {"is_climax": True, "cast_count": 2}]), 1)
        ucb = UCB1DirectionSelector(["alpha", "beta"])
        self.assertEqual(ucb.select(), "alpha")
        ucb.record("alpha", 0.1)
        self.assertEqual(ucb.select(), "beta")
        ucb.record("beta", 0.9)
        self.assertEqual(ucb.select(), "beta")
        hist: list[dict] = []
        credit = record_reflection_delta_credit(hist, "axis_180_flip", 70.0, 92.0)
        self.assertEqual(credit["outcome"], "improved")
        self.assertAlmostEqual(credit["delta"], 22.0, places=3)

        # Zero-network / zero-socket guard on default StoryRoom & NativeFilmEngine path.
        engine = NativeFilmEngine()
        with (
            mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("NETWORK_FORBIDDEN")) as mu,
            mock.patch.object(socket, "create_connection", side_effect=AssertionError("SOCKET_FORBIDDEN")) as ms,
        ):
            out = engine.run_wish_native(_NON_RAIN_WISHES[0], backend="wan22_apache", apache_only=True, dry_run=True)
            self.assertEqual(out["external_daemons_called"], 0)
            self.assertTrue(out["verified_pass"])
        self.assertEqual(mu.call_count, 0)
        self.assertEqual(ms.call_count, 0)

    def test_wave_d_test_file_hygiene(self) -> None:
        raw = Path(__file__).read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        tree = ast.parse(text, filename=Path(__file__).name)
        for node in tree.body:
            if isinstance(node, ast.Import):
                self.assertFalse(any(a.name.split(".")[0] == "torch" for a in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual((node.module or "").split(".")[0], "torch")


if __name__ == "__main__":
    unittest.main()
