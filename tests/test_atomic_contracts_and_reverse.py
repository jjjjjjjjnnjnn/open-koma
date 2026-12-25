"""Offline CPU tests for VIDEO.md reverse probe, motion QA, and atomic contracts."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3 import critic as critic_pkg
from koma_h3.audio_acting.acting_router import route_acting_audio
from koma_h3.contracts_types import (
    BackendCompilerProtocol,
    ClipCriticProtocol,
    MasterClock,
    RepairRouterProtocol,
    SeedPrunerProtocol,
    StyleContract,
    TemporalGrid,
    WorldMemoryProtocol,
)
from koma_h3.critic.alignment_audit import check_action_gag_diversity, check_first_frame_cleanliness
from koma_h3.critic.temporal_audit import compute_motion_curve, parse_freezedetect_log
from koma_h3.critic.voice_eval_plugins import (
    evaluate_motion_qa_bundle,
    verify_cross_block_rms_continuity,
    verify_post_aac_audio_peaks,
)
from koma_h3.reverse import (
    AI_EDIT_KINDS_7,
    LICENSE_GUARD_TAG,
    TRANSITION_KINDS_10,
    VISUAL_TAXONOMY_11,
    detect_24_to_30_cadence,
    extract_structural_priors,
    parse_ffprobe_json,
    parse_scene_cuts,
    parse_volumedetect_silencedetect,
    render_video_md_scaffold,
)
from koma_h3.reverse._probe_cli import main as video_probe_main
from koma_h3.runtime.backend_registry import DEFAULT_BACKEND_REGISTRY
from koma_h3.timing.seam_normalize import match_block_audio_rms
from koma_h3.runtime.code_render_spec import (
    CODE_RENDER_DOMAIN,
    build_code_render_workflow,
    compile_code_render_spec,
    compute_frames_per_beat,
    damped_spring_response,
    evaluate_easing,
)
from koma_h3.runtime.pi_h3_graph import (
    PI_H3_DWD_DECODE_NODE,
    build_pi_h3_workflow,
    pi_h3_runtime_metadata,
)
from koma_h3.runtime.prefix_stream_graph import (
    PREFIX_STREAM_ATTN_GUARD_NODE,
    PREFIX_STREAM_CLAMP_NODE,
    PREFIX_STREAM_DEFAULT_OVERLAP_FRAMES,
    PREFIX_STREAM_PREP_NODE,
    PREFIX_STREAM_RGB_ANCHOR_NODE,
    build_prefix_stream_workflow,
    prefix_stream_runtime_metadata,
)
from koma_h3.wish_brain.cast_world_vault import CastWorldVault
from koma_h3.wish_brain._concept_engine import generate_divergent_concepts
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._director_ir_dialects import validate_director_ir
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._motion_lexicon_core import (
    MotionLexicon,
    format_optical_directive,
    match_wish_motion_terms,
)
from koma_h3.wish_brain._motion_lexicon_data import DEFAULT_LEXICON_PATH, EXCLUDED_WEB_PACKS
from koma_h3.memory.world_ledger import WorldStateLedger, WorldStateSnapshot


def _fake_win_path() -> str:
    sep = chr(92)
    return sep.join(["C:", "Users", "sample_actor", "Videos", "ref_clip.mp4"])


def _fake_posix_path() -> str:
    return "/".join(["", "home", "sample_actor", "clips", "ref_clip.mp4"])


def _fake_email() -> str:
    return "@".join(["author", "example.invalid"])


def _load_manifest() -> dict:
    manifest_path = REPO_ROOT / "config" / "h3_model_manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _strict_json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


class TestReverseVideoProbe(unittest.TestCase):
    def test_taxonomy_counts_11_7_10(self) -> None:
        self.assertEqual(len(VISUAL_TAXONOMY_11), 11)
        self.assertEqual(len(set(VISUAL_TAXONOMY_11)), 11)
        self.assertEqual(len(AI_EDIT_KINDS_7), 7)
        self.assertEqual(len(set(AI_EDIT_KINDS_7)), 7)
        self.assertEqual(len(TRANSITION_KINDS_10), 10)
        self.assertEqual(len(set(TRANSITION_KINDS_10)), 10)
        self.assertEqual(LICENSE_GUARD_TAG, "ideas_only_do_not_copy")
        self.assertIn("code_render", VISUAL_TAXONOMY_11)
        self.assertIn("lip_sync", AI_EDIT_KINDS_7)
        self.assertIn("glitch", TRANSITION_KINDS_10)

    def test_parse_ffprobe_json_dict_and_string_sanitizes_paths(self) -> None:
        win_p = _fake_win_path()
        email = _fake_email()
        payload = {
            "format": {
                "filename": win_p,
                "duration": "12.500",
                "size": "2500000",
                "bit_rate": "1600000",
                "tags": {
                    "encoder": "Lavf61.1.100",
                    "comment": f"Wxmm_transcode contact {email} path {_fake_posix_path()}",
                    "aigc": "Label=1",
                },
            },
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "width": 1280,
                    "height": 720,
                    "avg_frame_rate": "30000/1001",
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2,
                },
            ],
        }
        meta_dict = parse_ffprobe_json(payload)
        meta_str = parse_ffprobe_json(json.dumps(payload))
        self.assertEqual(meta_dict, meta_str)
        self.assertEqual(meta_dict["source_name"], "ref_clip.mp4")
        self.assertAlmostEqual(meta_dict["duration"], 12.5, places=3)
        self.assertEqual(meta_dict["size_bytes"], 2500000)
        self.assertAlmostEqual(meta_dict["bitrate_kbps"], 1600.0, places=1)
        self.assertEqual((meta_dict["width"], meta_dict["height"]), (1280, 720))
        self.assertAlmostEqual(meta_dict["fps"], 29.97, places=2)
        self.assertEqual(meta_dict["total_frames_est"], int(round(12.5 * 29.97)))
        self.assertEqual(meta_dict["video_codec"], "h264")
        self.assertEqual(meta_dict["pix_fmt"], "yuv420p")
        self.assertTrue(meta_dict["has_audio"])
        self.assertEqual(meta_dict["audio_codec"], "aac")
        self.assertEqual(meta_dict["audio_sample_rate"], 48000)
        self.assertEqual(meta_dict["audio_channels"], 2)
        self.assertIn("Wxmm_", meta_dict["transcoded_hints"])
        self.assertIn("aigc", meta_dict["aigc_hints"])

        blob = _strict_json(meta_dict)
        self.assertNotIn("sample_actor", blob)
        self.assertNotIn(email, blob)

    def test_parse_ffprobe_json_handles_missing_audio_and_zero_fps(self) -> None:
        meta = parse_ffprobe_json({
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "vp9", "avg_frame_rate": "0/0", "width": 640, "height": 360}
            ],
        })
        self.assertFalse(meta["has_audio"])
        self.assertIsNone(meta["audio_codec"])
        self.assertEqual(meta["fps"], 30.0)
        self.assertEqual(meta["total_frames_est"], 150)

    def test_parse_volumedetect_silencedetect(self) -> None:
        stderr = (
            "[Parsed_volumedetect_0] mean_volume: -18.4 dB\n"
            "[Parsed_volumedetect_0] max_volume: -2.1 dB\n"
            "[silencedetect] silence_start: 1.250\n"
            "[silencedetect] silence_end: 2.100 | silence_duration: 0.850\n"
            "[silencedetect] silence_start: 5.0\n"
            "[silencedetect] silence_end: 5.6 | silence_duration: 0.6\n"
        )
        res = parse_volumedetect_silencedetect(stderr)
        self.assertEqual(res["mean_volume_db"], -18.4)
        self.assertEqual(res["max_volume_db"], -2.1)
        self.assertEqual(len(res["silences"]), 2)
        self.assertEqual(res["silences"][0], {"start": 1.25, "end": 2.1, "duration": 0.85})

        silent_res = parse_volumedetect_silencedetect("mean_volume: -inf dB\nmax_volume: -inf dB\n")
        self.assertIsNone(silent_res["mean_volume_db"])
        self.assertIsNone(silent_res["max_volume_db"])
        _strict_json(silent_res)

    def test_parse_scene_cuts_dedup_and_frame_annotations(self) -> None:
        stderr = (
            "frame:0 pts_time:0.10\n"
            "frame:1 pts_time:2.40\n"
            "frame:2 pts_time:2.55\n"
            "frame:3 pts_time:6.00\n"
            "frame:4 pts_time:9.90\n"
        )
        shots = parse_scene_cuts(stderr, 10.0, min_shot_sec=0.35, fps=24.0)
        self.assertEqual(len(shots), 3)
        self.assertEqual(shots[0]["start"], 0.0)
        self.assertEqual(shots[0]["end"], 2.4)
        self.assertEqual(shots[0]["start_frame"], 0)
        self.assertEqual(shots[0]["end_frame"], 58)
        self.assertEqual(shots[0]["frame_range"], "@0-@58")
        self.assertEqual(shots[2]["end"], 10.0)

    def test_parse_scene_cuts_one_take_and_zero_duration(self) -> None:
        self.assertEqual(parse_scene_cuts("pts_time:1.0", 0.0), [])
        shots = parse_scene_cuts("", 8.0, fps=30.0)
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0]["duration"], 8.0)
        self.assertEqual(shots[0]["end_frame"], 240)

    def test_detect_24_to_30_cadence_positive(self) -> None:
        # 1 duplicate every 5th frame diff => 20% duplicate ratio, period = 5.
        diffs = [0.06, 0.05, 0.07, 0.04, 0.0005] * 12
        res = detect_24_to_30_cadence(diffs, fps=30.0)
        self.assertTrue(res["valid"])
        self.assertTrue(res["detected"])
        self.assertEqual(res["likely_source_fps"], 24.0)
        self.assertAlmostEqual(res["duplicate_ratio"], 0.2, places=3)
        self.assertEqual(res["median_gap"], 5.0)
        self.assertGreaterEqual(res["period_consistency"], 0.9)

    def test_detect_24_to_30_cadence_negative_cases(self) -> None:
        native_30 = [0.04] * 40
        res_n = detect_24_to_30_cadence(native_30, fps=30.0)
        self.assertFalse(res_n["detected"])
        self.assertEqual(res_n["reason"], "no_periodic_duplicates")

        static_hold = [0.0] * 40
        res_s = detect_24_to_30_cadence(static_hold, fps=30.0)
        self.assertFalse(res_s["detected"])
        self.assertEqual(res_s["reason"], "static_or_lower_cadence")

        fps_24 = [0.05, 0.05, 0.05, 0.05, 0.0] * 12
        res_24 = detect_24_to_30_cadence(fps_24, fps=24.0)
        self.assertFalse(res_24["detected"])
        self.assertEqual(res_24["reason"], "container_fps_not_30")

        res_short = detect_24_to_30_cadence([0.05, 0.0], fps=30.0)
        self.assertFalse(res_short["detected"])
        self.assertEqual(res_short["reason"], "insufficient_samples")

        res_nan = detect_24_to_30_cadence([0.05, float("nan"), 0.0] * 5, fps=30.0)
        self.assertFalse(res_nan["valid"])
        self.assertFalse(res_nan["detected"])

    def test_render_video_md_scaffold_clean_room_and_lf(self) -> None:
        meta = parse_ffprobe_json({
            "format": {"filename": _fake_win_path(), "duration": "8.0", "size": "800000", "bit_rate": "800000"},
            "streams": [{"codec_type": "video", "codec_name": "h264", "width": 1280, "height": 720, "avg_frame_rate": "24/1"}],
        })
        shots = parse_scene_cuts("pts_time:4.0\n", 8.0, fps=24.0)
        audio = {"mean_volume_db": -19.0, "max_volume_db": -3.0, "silences": [{"start": 2.0, "end": 2.6, "duration": 0.6}]}
        md = render_video_md_scaffold(meta, shots, audio, source_label=_fake_win_path())
        self.assertIn(f"license_guard: {LICENSE_GUARD_TAG}", md)
        self.assertIn("@0-@96", md)
        self.assertNotIn("\r", md)
        self.assertNotIn("sample_actor", md)
        for cls_name in VISUAL_TAXONOMY_11:
            self.assertIn(cls_name, md)
        for ed in AI_EDIT_KINDS_7:
            self.assertIn(ed, md)
        for tr in TRANSITION_KINDS_10:
            self.assertIn(tr, md)

    def test_extract_structural_priors_excludes_copied_content(self) -> None:
        meta = parse_ffprobe_json({
            "format": {
                "filename": _fake_win_path(),
                "duration": "10.0",
                "tags": {"title": "SECRET_DIALOGUE_LINE", "comment": "DO_NOT_COPY_PIXEL_HASH"},
            },
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080, "avg_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "sample_rate": 48000, "channels": 2},
            ],
        })
        shots = parse_scene_cuts("pts_time:3.0\npts_time:7.0\n", 10.0, fps=30.0)
        audio = {"mean_volume_db": -18.0, "max_volume_db": -2.2, "silences": [{"start": 1.0, "end": 2.0, "duration": 1.0}]}
        cad = detect_24_to_30_cadence([0.05, 0.05, 0.05, 0.05, 0.0] * 10, fps=30.0)
        priors = extract_structural_priors(meta, shots, audio, cadence_report=cad)
        self.assertEqual(priors["license_guard"], LICENSE_GUARD_TAG)
        self.assertTrue(priors["copied_content_excluded"])
        self.assertEqual(priors["shot_count"], 3)
        self.assertEqual(priors["cut_count"], 2)
        self.assertEqual(priors["normalized_cut_points"], [0.3, 0.7])
        self.assertAlmostEqual(priors["silence_ratio"], 0.1, places=4)
        self.assertTrue(priors["cadence_hints"]["likely_24_to_30"])
        self.assertEqual(priors["allowed_taxonomy_counts"], {"visual_taxonomy": 11, "ai_edit_kinds": 7, "transition_kinds": 10})
        blob = _strict_json(priors)
        self.assertNotIn("SECRET_DIALOGUE_LINE", blob)
        self.assertNotIn("sample_actor", blob)

    def test_video_probe_cli_missing_input_returns_nonzero(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            rc = video_probe_main(["does_not_exist_clip_12345.mp4"])
        self.assertEqual(rc, 1)


class TestMotionQA(unittest.TestCase):
    def test_parse_freezedetect_flags_unplanned_freeze(self) -> None:
        log = (
            "[freezedetect @ 00] lavfi.freezedetect.freeze_start: 1.0\n"
            "[freezedetect @ 00] lavfi.freezedetect.freeze_duration: 1.1\n"
            "[freezedetect @ 00] lavfi.freezedetect.freeze_end: 2.1\n"
        )
        res = parse_freezedetect_log(log, max_unplanned_freeze_s=0.5)
        self.assertFalse(res["passed"])
        self.assertIn("dead_freeze_motion", res["defect_codes"])
        self.assertEqual(len(res["unplanned_freezes"]), 1)

    def test_parse_freezedetect_exempts_planned_tome_hold(self) -> None:
        log = (
            "lavfi.freezedetect.freeze_start: 2.0\n"
            "lavfi.freezedetect.freeze_duration: 1.4\n"
            "lavfi.freezedetect.freeze_end: 3.4\n"
        )
        exempt = parse_freezedetect_log(
            log,
            max_unplanned_freeze_s=0.5,
            planned_holds=[{"start": 2.0, "end": 3.5, "kind": "tome_hold"}],
        )
        self.assertTrue(exempt["passed"])
        self.assertEqual(exempt["defect_codes"], [])
        self.assertTrue(exempt["freezes"][0]["planned_hold_exempt"])

        partial = parse_freezedetect_log(log, max_unplanned_freeze_s=0.5, planned_holds=[(2.0, 2.5)])
        self.assertFalse(partial["passed"])
        self.assertAlmostEqual(partial["total_unplanned_freeze_s"], 0.9, places=3)

        bad_hold = parse_freezedetect_log(log, planned_holds=[(float("nan"), 3.0)])
        self.assertFalse(bad_hold["passed"])
        self.assertFalse(bad_hold["valid"])

    def test_parse_freezedetect_open_ended_freeze_fails_closed(self) -> None:
        log = "lavfi.freezedetect.freeze_start: 4.0\n"
        res = parse_freezedetect_log(log, max_unplanned_freeze_s=0.5)
        self.assertFalse(res["passed"])
        self.assertIn("dead_freeze_motion", res["defect_codes"])
        self.assertTrue(res["freezes"][0]["open_ended"])

    def test_compute_motion_curve_active_vs_frozen(self) -> None:
        active = np.zeros((16, 64, 64, 3), dtype=np.float32)
        for i in range(16):
            x = 4 + i * 3
            active[i, 16:48, x : x + 16, :] = 0.85
        ok_res = compute_motion_curve(active, fps=24.0, min_active_ratio=0.35)
        self.assertTrue(ok_res["passed"], ok_res)
        self.assertFalse(ok_res["flatline_detected"])
        self.assertFalse(ok_res["ken_burns_suspected"])
        self.assertGreaterEqual(ok_res["active_ratio"], 0.9)

        frozen = np.full((16, 32, 32, 3), 0.3, dtype=np.float32)
        fz_res = compute_motion_curve(frozen, fps=24.0, min_active_ratio=0.35)
        self.assertFalse(fz_res["passed"])
        self.assertTrue(fz_res["flatline_detected"])
        self.assertIn("dead_freeze_motion", fz_res["defect_codes"])

    def test_compute_motion_curve_detects_ken_burns_pan(self) -> None:
        rng = np.random.default_rng(123)
        base = rng.random((48, 48, 3), dtype=np.float32)
        panned = np.stack([np.roll(base, shift=i * 2, axis=1) for i in range(12)], axis=0)
        res = compute_motion_curve(panned, fps=24.0)
        self.assertFalse(res["passed"])
        self.assertTrue(res["ken_burns_suspected"])
        self.assertGreaterEqual(res["camera_explained_ratio"], 0.85)
        self.assertIn("dead_freeze_motion", res["defect_codes"])

    def test_compute_motion_curve_non_finite_fail_closed(self) -> None:
        nan_frames = np.zeros((6, 16, 16, 3), dtype=np.float32)
        nan_frames[2, 3, 4, 0] = float("nan")
        r_nan = compute_motion_curve(nan_frames, fps=24.0)
        self.assertFalse(r_nan["passed"])
        self.assertFalse(r_nan["valid"])
        _strict_json(r_nan)

        inf_frames = np.zeros((6, 16, 16, 3), dtype=np.float32)
        inf_frames[1, 0, 0, 1] = float("inf")
        r_inf = compute_motion_curve(inf_frames, fps=24.0)
        self.assertFalse(r_inf["passed"])
        _strict_json(r_inf)

        r_fps = compute_motion_curve(np.zeros((4, 8, 8, 3), dtype=np.float32), fps=0.0)
        self.assertFalse(r_fps["passed"])

    def test_verify_post_aac_audio_peaks_scalar_and_pcm(self) -> None:
        self.assertTrue(verify_post_aac_audio_peaks(-2.1, ceiling_dbtp=-2.0)["passed"])
        hot = verify_post_aac_audio_peaks(-1.5, ceiling_dbtp=-2.0)
        self.assertFalse(hot["passed"])
        self.assertEqual(hot["defect_codes"], ["audio_true_peak_exceeded"])

        t = np.linspace(0.0, 0.1, 4800, endpoint=False)
        safe_pcm = 0.5 * np.sin(2.0 * math.pi * 440.0 * t)
        loud_pcm = 0.95 * np.sin(2.0 * math.pi * 440.0 * t)
        self.assertTrue(verify_post_aac_audio_peaks(safe_pcm, ceiling_dbtp=-2.0)["passed"])
        self.assertFalse(verify_post_aac_audio_peaks(loud_pcm, ceiling_dbtp=-2.0)["passed"])

        sil = verify_post_aac_audio_peaks(np.zeros(1024, dtype=np.float32), ceiling_dbtp=-2.0)
        self.assertTrue(sil["passed"])
        self.assertTrue(sil["is_silence"])

        for bad in (float("nan"), float("inf"), True, None, []):
            res = verify_post_aac_audio_peaks(bad, ceiling_dbtp=-2.0)
            self.assertFalse(res["passed"])
            self.assertIn("audio_true_peak_exceeded", res["defect_codes"])
            _strict_json(res)

    def test_verify_cross_block_rms_continuity_858_vs_12(self) -> None:
        bad = verify_cross_block_rms_continuity([-18.0, -26.58], max_delta_db=2.5)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["defect_codes"], ["audio_rms_jump"])
        self.assertAlmostEqual(bad["max_delta_db_observed"], 8.58, places=2)

        good = verify_cross_block_rms_continuity([-18.0, -19.2, -18.5], max_delta_db=2.5)
        self.assertTrue(good["passed"])
        self.assertEqual(good["defect_codes"], [])
        self.assertAlmostEqual(good["max_delta_db_observed"], 1.2, places=2)

        self.assertFalse(verify_cross_block_rms_continuity([])["passed"])
        self.assertFalse(verify_cross_block_rms_continuity([-18.0, float("nan")])["passed"])

    def test_check_action_gag_diversity_cap_2(self) -> None:
        ok = check_action_gag_diversity(["slapstick_slip", "deadpan_blink", "slapstick_slip"], max_repeats=2)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["offending_tags"], {})

        bad = check_action_gag_diversity(["spit_take", "blink", "Spit_Take", "spit_take"], max_repeats=2)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["defect_codes"], ["repetitive_action_gag"])
        self.assertEqual(bad["offending_tags"], {"spit_take": 3})

    def test_check_first_frame_cleanliness_flags_clutter(self) -> None:
        clean = check_first_frame_cleanliness("Overcast rainy station platform, girl under clear umbrella, crisp cel ink")
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["defect_codes"], [])

        cluttered = check_first_frame_cleanliness(
            'Crowded neon billboard saying "SALE 50% OFF" and UI overlay showing 1280 99.5% $499'
        )
        self.assertFalse(cluttered["passed"])
        self.assertEqual(cluttered["defect_codes"], ["first_frame_text_clutter"])

        ocr_bad = check_first_frame_cleanliness("Clean room", ocr_tokens=["OPEN", "24H", "SALE", "MENU"])
        self.assertFalse(ocr_bad["passed"])
        self.assertEqual(ocr_bad["defect_codes"], ["first_frame_text_clutter"])

    def test_evaluate_motion_qa_bundle_critic_gates_compat(self) -> None:
        active = np.zeros((12, 48, 48, 3), dtype=np.float32)
        for i in range(12):
            active[i, 12:36, 4 + i * 2 : 20 + i * 2, :] = 0.8
        pass_bundle = evaluate_motion_qa_bundle(
            block_id="block_01",
            freezedetect_log="",
            frames_rgb=active,
            fps=24.0,
            audio_peak_dbtp_or_samples=-2.5,
            block_rms_dbfs=[-18.0, -19.2],
            gag_tags=["rain_drip", "blink"],
            first_frame_prompt="Quiet overcast courtyard, crisp cel ink shadow planes",
        )
        self.assertTrue(pass_bundle["overall_pass"], pass_bundle)
        self.assertEqual(pass_bundle["defect_codes"], [])
        self.assertIn("G2_visual_physics", pass_bundle["gates"])
        self.assertIn("G3_audio_acting", pass_bundle["gates"])
        self.assertIn("G4_continuity", pass_bundle["gates"])
        self.assertIn("G5_taste_intent", pass_bundle["gates"])
        _strict_json(pass_bundle)

        fail_bundle = evaluate_motion_qa_bundle(
            block_id="block_02",
            freezedetect_log="freeze_start: 0.0\nfreeze_duration: 1.5\nfreeze_end: 1.5\n",
            audio_peak_dbtp_or_samples=-0.8,
            block_rms_dbfs=[-18.0, -26.58],
            gag_tags=["trip", "trip", "trip"],
            first_frame_prompt="Dense text newspaper billboard",
        )
        self.assertFalse(fail_bundle["overall_pass"])
        for code in ("dead_freeze_motion", "audio_true_peak_exceeded", "audio_rms_jump", "repetitive_action_gag", "first_frame_text_clutter"):
            self.assertIn(code, fail_bundle["defect_codes"])
        _strict_json(fail_bundle)

    def test_critic_init_exports_motion_qa_and_existing_symbols(self) -> None:
        expected = (
            "GATE_NAMES",
            "DEFAULT_GATE_THRESHOLDS",
            "estimate_eff_dps_from_frames",
            "evaluate_block_gates",
            "run_critic_fuzz_gate",
            "parse_freezedetect_log",
            "compute_motion_curve",
            "verify_post_aac_audio_peaks",
            "verify_cross_block_rms_continuity",
            "check_action_gag_diversity",
            "check_first_frame_cleanliness",
            "evaluate_motion_qa_bundle",
        )
        for name in expected:
            self.assertIn(name, critic_pkg.__all__)
            self.assertTrue(hasattr(critic_pkg, name))


class TestAtomicContractsAndBackends(unittest.TestCase):
    def test_temporal_grid_rules_and_validation(self) -> None:
        g_h3 = TemporalGrid("17k+5", 24)
        self.assertEqual(g_h3.align(120), 124)
        self.assertTrue(g_h3.validate(124))
        self.assertFalse(g_h3.validate(125))

        g_wan = TemporalGrid("4n+1", 16)
        self.assertEqual(g_wan.align(80), 81)
        self.assertTrue(g_wan.validate(81))
        self.assertFalse(g_wan.validate(80))

        g_exact = TemporalGrid("exact_fps", 24)
        self.assertEqual(g_exact.frames_for_duration(2.5), 60)
        self.assertTrue(g_exact.validate(60))

        with self.assertRaises(ValueError):
            TemporalGrid("invalid_rule", 24)
        with self.assertRaises(ValueError):
            g_h3.align(True)  # type: ignore[arg-type]

    def test_master_clock_and_style_contract_defaults_and_guards(self) -> None:
        mc = MasterClock()
        self.assertEqual(mc.audio_peak_ceiling_dbtp, -2.0)
        self.assertEqual(mc.cross_block_rms_tolerance_db, 2.5)
        _strict_json(mc.to_dict())

        with self.assertRaises(ValueError):
            MasterClock(source="beat_grid", bpm=None)
        with self.assertRaises(ValueError):
            MasterClock(audio_peak_ceiling_dbtp=0.5)

        sc = StyleContract()
        self.assertEqual(sc.max_border_luma, 215.0)
        self.assertEqual(sc.max_same_gag_count, 2)
        self.assertTrue(sc.clean_first_frame_no_text)
        self.assertEqual(sc.draft_resolution, (832, 480))
        self.assertEqual(sc.hero_resolution, (3840, 2160))
        _strict_json(sc.to_dict())

    def test_protocol_conformance_runtime_checkable(self) -> None:
        ledger = WorldStateLedger()
        self.assertIsInstance(ledger, WorldMemoryProtocol)
        for proto in (SeedPrunerProtocol, ClipCriticProtocol, RepairRouterProtocol, BackendCompilerProtocol, WorldMemoryProtocol):
            self.assertTrue(hasattr(proto, "__protocol_attrs__") or callable(proto))

    def test_world_state_ledger_retention_and_unmotivated_reset(self) -> None:
        ledger = WorldStateLedger(
            initial_state=WorldStateSnapshot(
                block_id="init",
                lighting_state="overcast_rain",
                prop_states={"umbrella": "open"},
                character_marks_or_injuries={"akira_demo": "bandaged_left_wrist"},
                palette_drain_or_weather="heavy_rain",
                active_location="station_platform",
            )
        )
        # Carry forward with zero transitions => clean.
        s1 = ledger.advance_block("block_01", {}, reason="continue_rain")
        self.assertEqual(s1.character_marks_or_injuries["akira_demo"], "bandaged_left_wrist")
        self.assertEqual(s1.prop_states["umbrella"], "open")
        self.assertTrue(ledger.validate_continuity()["valid"])

        # Unmotivated mark removal & location cut => detected.
        ledger_bad = WorldStateLedger(
            initial_state=WorldStateSnapshot(
                block_id="b0",
                lighting_state="overcast_rain",
                character_marks_or_injuries={"akira_demo": "cheek_scratch"},
                active_location="rooftop",
            )
        )
        ledger_bad.advance_block(
            "b1",
            {"character_marks_or_injuries": {"akira_demo": ""}, "active_location": "classroom"},
            reason="oops_forgot",
        )
        report = ledger_bad.validate_continuity()
        self.assertFalse(report["valid"])
        codes = {v["code"] for v in report["violations"]}
        self.assertIn("unmotivated_state_reset", codes)
        self.assertIn("unmotivated_location_cut", codes)

        # Explicit revert: + cut_location: reasons validate cleanly.
        ledger_ok = WorldStateLedger(
            initial_state=WorldStateSnapshot(
                block_id="b0",
                lighting_state="overcast_rain",
                character_marks_or_injuries={"akira_demo": "cheek_scratch"},
                active_location="rooftop",
            )
        )
        ledger_ok.advance_block(
            "b1",
            {"character_marks_or_injuries": {"akira_demo": ""}, "active_location": "classroom", "lighting_state": "warm_window"},
            reason="revert: time_skip_next_morning; cut_location: enter_classroom",
        )
        self.assertTrue(ledger_ok.validate_continuity()["valid"])

    def test_director_ir_native_4n1_for_wan22_and_longlive_v2(self) -> None:
        wish = "做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片"
        spec = parse_wish(wish)
        vault = CastWorldVault(seed_defaults=True)
        anchors = vault.resolve_cast(spec.cast_ids, include_worlds=True)
        winner = generate_divergent_concepts(spec, k=3).winner

        for backend_id in ("wan22_apache", "longlive_v2_apache"):
            grid = DEFAULT_BACKEND_REGISTRY.get(backend_id).temporal_grid()
            self.assertEqual(grid.rule, "4n+1")
            ledger = WorldStateLedger(vault=vault)
            ir = compile_director_ir(
                spec,
                winner,
                cast_anchors=anchors,
                temporal_grid=grid,
                world_ledger=ledger,
            )
            self.assertEqual(ir.temporal_grid_rule, "4n+1")
            for blk in ir.blocks:
                self.assertEqual((blk.frame_count - 1) % 4, 0, f"{backend_id} {blk.block_id}: {blk.frame_count}")
            val = validate_director_ir(ir)
            self.assertTrue(val["valid"], val)

    def test_director_ir_exact_fps_for_code_render_spec(self) -> None:
        spec = parse_wish("做一个12秒简洁几何动画演示")
        winner = generate_divergent_concepts(spec, k=3).winner
        grid = DEFAULT_BACKEND_REGISTRY.get("code_render_spec").temporal_grid()
        clock = MasterClock(source="beat_grid", bpm=120.0, block_durations_ms=(4000, 4000))
        style_c = StyleContract(focal_mm=35, max_border_luma=210.0)
        ledger = WorldStateLedger()
        ir = compile_director_ir(
            spec,
            winner,
            temporal_grid=grid,
            master_clock=clock,
            style_contract=style_c,
            world_ledger=ledger,
        )
        d = ir.to_dict()
        self.assertEqual(d["temporal_grid_rule"], "exact_fps")
        self.assertEqual(d["master_clock"]["source"], "beat_grid")
        self.assertEqual(d["style_contract"]["focal_mm"], 35)
        self.assertIn("world_state_transitions", d)
        self.assertTrue(d["world_state_valid"])
        val = validate_director_ir(ir)
        self.assertTrue(val["valid"], val)

    def test_code_render_spec_domain_isolation_and_loop_guard(self) -> None:
        self.assertAlmostEqual(compute_frames_per_beat(24, 120.0), 12.0, places=6)
        self.assertGreater(damped_spring_response(0.5, damping_ratio=0.72), 0.9)
        self.assertAlmostEqual(evaluate_easing(0.0, "ease_out_cubic"), 0.0, places=6)
        self.assertAlmostEqual(evaluate_easing(1.0, "ease_out_cubic"), 1.0, places=6)

        spec = compile_code_render_spec(title="demo_loop", duration_s=2.0, fps=24, bpm=120.0, seamless_loop=True)
        self.assertEqual(spec["render_domain"], CODE_RENDER_DOMAIN)
        self.assertTrue(spec["loop_guard"]["endpoint_duplicate_dropped"])
        self.assertEqual(spec["loop_guard"]["unique_cycle_frames"], spec["frame_count"] - 1)
        _strict_json(spec)

        with self.assertRaises(ValueError):
            compile_code_render_spec(target_master_domain="raster_only")

        wf = build_code_render_workflow(None, "title card", frames=48, fps=24)
        self.assertEqual(wf["1"]["class_type"], "CodeRenderSpecNode")

    def test_backend_registry_selection_and_apache_only(self) -> None:
        ids = set(DEFAULT_BACKEND_REGISTRY.ids())
        for expected_id in ("minimax_h3", "pi_h3_dwd", "h3_prefix_stream", "wan22_apache", "longlive_v2_apache", "code_render_spec"):
            self.assertIn(expected_id, ids)

        self.assertEqual(DEFAULT_BACKEND_REGISTRY.select("auto", vram_gb=8.0, apache_only=False).backend_id, "minimax_h3")
        self.assertEqual(DEFAULT_BACKEND_REGISTRY.select("auto", vram_gb=8.0, apache_only=True).backend_id, "wan22_apache")
        self.assertFalse(DEFAULT_BACKEND_REGISTRY.get("code_render_spec").auto_eligible)
        self.assertEqual(DEFAULT_BACKEND_REGISTRY.get("longlive_v2_apache").runtime_metadata.get("quantization"), "NVFP4")

        with self.assertRaises(ValueError):
            DEFAULT_BACKEND_REGISTRY.select("minimax_h3", vram_gb=8.0, apache_only=True)

    def test_pi_h3_dwd_workflow_builder_and_version_gates(self) -> None:
        manifest = _load_manifest()
        meta = pi_h3_runtime_metadata()
        self.assertTrue(meta["skips_3d_video_vae_decode"])

        for n_steps in (2, 4):
            wf = build_pi_h3_workflow(manifest, "rainy rooftop", steps=n_steps, comfyui_version="0.48.0")
            class_types = {n["class_type"] for n in wf.values()}
            self.assertIn(PI_H3_DWD_DECODE_NODE, class_types)
            self.assertNotIn("VAEDecode", class_types)
            _strict_json(wf)

        with self.assertRaises(ValueError):
            build_pi_h3_workflow(manifest, "bad steps", steps=3, comfyui_version="0.48.0")
        with self.assertRaises(ValueError):
            build_pi_h3_workflow(manifest, "old comfy", steps=4, comfyui_version="0.44.0")
        with self.assertRaises(ValueError):
            build_pi_h3_workflow(manifest, "spark gate", steps=4, use_spark_attn=True, comfyui_version="0.47.0")

    def test_h3_prefix_stream_workflow_builder_and_guards(self) -> None:
        manifest = _load_manifest()
        meta = prefix_stream_runtime_metadata()
        self.assertEqual(meta["default_overlap_frames"], PREFIX_STREAM_DEFAULT_OVERLAP_FRAMES)
        self.assertEqual(PREFIX_STREAM_DEFAULT_OVERLAP_FRAMES, 39)

        wf = build_prefix_stream_workflow(manifest, "continuation block", overlap_frames=39)
        class_types = {n["class_type"] for n in wf.values()}
        for expected_node in (
            PREFIX_STREAM_PREP_NODE,
            PREFIX_STREAM_CLAMP_NODE,
            PREFIX_STREAM_RGB_ANCHOR_NODE,
            PREFIX_STREAM_ATTN_GUARD_NODE,
        ):
            self.assertIn(expected_node, class_types)
        _strict_json(wf)

        with self.assertRaises(ValueError):
            build_prefix_stream_workflow(manifest, "bad overlap", overlap_frames=0)
        with self.assertRaises(TypeError):
            build_prefix_stream_workflow(manifest, "removed dead params", shadow_floor=0.9, highlight_ceiling=0.5)
        with self.assertRaises(ValueError):
            build_prefix_stream_workflow(manifest, "bad clamp", spectral_clamp_sigma=1.5)
        with self.assertRaises(ValueError):
            build_prefix_stream_workflow(manifest, "bad sink", anchor_sink_mode="bogus")

    def test_match_block_audio_rms_cures_858_db_mismatch(self) -> None:
        t = np.linspace(0.0, 0.25, 8000, endpoint=False, dtype=np.float32)
        b1 = (0.178 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.float32)
        # Attenuate block 2 by 8.58 dB.
        b2 = (b1 * float(10.0 ** (-8.58 / 20.0))).astype(np.float32)
        matched, info = match_block_audio_rms([b1, b2], target_dbfs=-18.0, max_gain_db=10.0, peak_ceiling_dbtp=-2.0)
        self.assertAlmostEqual(info["max_adjacent_delta_before_db"], 8.58, places=1)
        self.assertLessEqual(info["max_adjacent_delta_after_db"], 2.5)
        self.assertTrue(verify_cross_block_rms_continuity([v for v in info["after_rms_dbfs"] if v is not None])["passed"])
        for blk in matched:
            self.assertTrue(verify_post_aac_audio_peaks(blk, ceiling_dbtp=-2.0)["passed"])
        _strict_json(info)

    def test_match_block_audio_rms_handles_silence_and_empty_safely(self) -> None:
        silence = np.zeros(2400, dtype=np.float32)
        empty = np.zeros(0, dtype=np.float32)
        t = np.linspace(0.0, 0.1, 2400, endpoint=False, dtype=np.float32)
        tone = (0.15 * np.sin(2.0 * math.pi * 400.0 * t)).astype(np.float32)
        matched, info = match_block_audio_rms([silence, empty, tone], target_dbfs=-18.0)
        self.assertEqual(info["silent_block_indices"], [0, 1])
        self.assertTrue(np.all(np.isfinite(matched[0])))
        self.assertTrue(np.all(np.isfinite(matched[2])))
        _strict_json(info)

        bad_blk = np.array([0.1, float("nan"), 0.2], dtype=np.float32)
        with self.assertRaises(ValueError):
            match_block_audio_rms([bad_blk])

    def test_acting_router_supports_gpt_sovits_chatterbox_and_rejects_biometric(self) -> None:
        g_dec = route_acting_audio("雨要停了。", voice_pref="gpt_sovits", voice_anchor_license="synthetic_cc0")
        self.assertEqual(g_dec.mode, "mode2_gpt_sovits_addguide")
        self.assertEqual(g_dec.engine, "GPT-SoVITS")

        c_dec = route_acting_audio("别回头。", voice_pref="chatterbox", voice_anchor_license="synthetic_cc0")
        self.assertEqual(c_dec.mode, "mode2_chatterbox_addguide")
        self.assertEqual(c_dec.engine, "Chatterbox")

        with self.assertRaises(ValueError):
            route_acting_audio("你好。", voice_pref="gpt_sovits", voice_clone_is_biometric=True)
        for bad_lic in ("personal", "biometric", "cloned_real_person"):
            with self.assertRaises(ValueError):
                route_acting_audio("你好。", voice_pref="chatterbox", voice_anchor_license=bad_lic)

    def test_zero_top_level_torch_import_invariant(self) -> None:
        targets = [
            REPO_ROOT / "koma_h3" / "reverse" / "__init__.py",
            REPO_ROOT / "koma_h3" / "reverse" / "_probe_commands.py",
            REPO_ROOT / "koma_h3" / "critic" / "temporal_audit.py",
            REPO_ROOT / "koma_h3" / "critic" / "__init__.py",
            REPO_ROOT / "koma_h3" / "contracts_types" / "__init__.py",
            REPO_ROOT / "koma_h3" / "memory" / "world_ledger.py",
            REPO_ROOT / "koma_h3" / "runtime" / "pi_h3_graph.py",
            REPO_ROOT / "koma_h3" / "runtime" / "prefix_stream_graph.py",
            REPO_ROOT / "koma_h3" / "runtime" / "code_render_spec.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_motion_lexicon_core.py",
        ]
        for path in targets:
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {path.name}")
            self.assertNotIn(b"\r", raw, f"CR found in {path.name}")
            tree = ast.parse(raw.decode("utf-8"), filename=path.name)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    self.assertFalse(
                        any(a.name.split(".")[0] == "torch" for a in node.names),
                        f"Top-level torch import in {path.name}",
                    )
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(
                        (node.module or "").split(".")[0],
                        "torch",
                        f"Top-level from-torch import in {path.name}",
                    )

    def test_clean_room_zero_os_home_paths_or_pii(self) -> None:
        win_home_re = re.compile(r"[A-Za-z]:\\Users\\")
        posix_home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
        email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        owned = [
            REPO_ROOT / "koma_h3" / "reverse" / "__init__.py",
            REPO_ROOT / "koma_h3" / "reverse" / "_probe_commands.py",
            REPO_ROOT / "koma_h3" / "critic" / "temporal_audit.py",
        ]
        for path in owned:
            txt = path.read_text(encoding="utf-8")
            self.assertIsNone(win_home_re.search(txt), f"Windows home path in {path.name}")
            self.assertIsNone(posix_home_re.search(txt), f"POSIX home path in {path.name}")
            self.assertIsNone(email_re.search(txt), f"Email found in {path.name}")


class TestMotionLexicon(unittest.TestCase):
    def test_lexicon_168_entries_no_web_packs_and_size_budget(self) -> None:
        self.assertTrue(DEFAULT_LEXICON_PATH.is_file())
        raw = DEFAULT_LEXICON_PATH.read_bytes()
        self.assertLessEqual(len(raw), 120 * 1024)
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        lex = MotionLexicon()
        self.assertEqual(len(lex), 168)
        self.assertEqual(lex.source, "config/motion_prompt_lexicon.json")
        for entry in lex.entries:
            self.assertNotIn(entry.pack, EXCLUDED_WEB_PACKS)
            self.assertIn(entry.domain, ("neural_video", "code_render_isolated"))

    def test_multilingual_cn_en_jp_resolution(self) -> None:
        lex = MotionLexicon()
        cn_slugs = {m.entry.slug for m in lex.match_wish_tokens("推镜头 逆光 轮廓光", domain="neural_video")}
        self.assertTrue({"dolly-in", "backlighting", "rim-light"}.issubset(cn_slugs), cn_slugs)

        en_slugs = {m.entry.slug for m in lex.match_wish_tokens("dolly-in with rim light", domain="neural_video")}
        self.assertTrue({"dolly-in", "rim-light"}.issubset(en_slugs), en_slugs)

        jp_slugs = {m.entry.slug for m in lex.match_wish_tokens("パン 逆光", domain="neural_video")}
        self.assertTrue({"pan", "backlighting"}.issubset(jp_slugs), jp_slugs)

        self.assertEqual(lex.resolve_term("希区柯克变焦").slug, "dolly-zoom-vertigo")  # type: ignore[union-attr]

    def test_word_boundary_prevents_japan_expands_matching_pan(self) -> None:
        hits = match_wish_motion_terms("A quiet street in Japan expands smoothly", domain="neural_video")
        slugs = {m.entry.slug for m in hits}
        self.assertNotIn("pan", slugs)
        self.assertNotIn("whip-pan", slugs)

    def test_domain_isolation_neural_vs_code_render(self) -> None:
        neural_hits = match_wish_motion_terms("弹性入场 pop-in", domain="neural_video")
        self.assertEqual(len(neural_hits), 0)

        code_hits = match_wish_motion_terms("弹性入场 pop-in", domain="code_render_isolated")
        self.assertIn("pop-in", {m.entry.slug for m in code_hits})

    def test_anti_slop_excludes_blacklisted_terms(self) -> None:
        raw_hits = match_wish_motion_terms("neon sign", domain="neural_video", forbidden_terms=())
        self.assertIn("neon-sign", {m.entry.slug for m in raw_hits})

        filtered_hits = match_wish_motion_terms("neon sign", domain="neural_video", forbidden_terms=("neon",))
        self.assertNotIn("neon-sign", {m.entry.slug for m in filtered_hits})

    def test_parse_wish_to_director_ir_injects_optical_lexicon(self) -> None:
        spec = parse_wish("推镜头 逆光 日漫雨夜对峙 无AI味")
        slugs = {t["slug"] for t in spec.resolved_motion_terms}
        self.assertTrue({"dolly-in", "backlighting"}.issubset(slugs), slugs)
        winner = generate_divergent_concepts(spec, k=3).winner
        ir = compile_director_ir(spec, winner)
        det = ir.blocks[0].prompt_sections.detailed_description
        self.assertIn("[Camera/Optics Lexicon]", det)
        self.assertIn("Dolly in", det)
        self.assertTrue(validate_director_ir(ir)["valid"])

        plain_spec = parse_wish("一个简单的日漫场景")
        self.assertEqual(plain_spec.resolved_motion_terms, ())
        self.assertEqual(format_optical_directive(()), "")
        plain_ir = compile_director_ir(plain_spec, generate_divergent_concepts(plain_spec, k=3).winner)
        self.assertNotIn("[Camera/Optics Lexicon]", plain_ir.blocks[0].prompt_sections.detailed_description)


if __name__ == "__main__":
    unittest.main()
