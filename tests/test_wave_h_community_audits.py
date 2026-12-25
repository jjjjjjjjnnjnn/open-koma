"""Wave H community audit regression suite (pure CPU + NumPy, zero torch/cv2/network)."""

from __future__ import annotations

import ast
from fractions import Fraction
import json
import math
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

from koma_h3.contracts_types import BeatGridSpec, CameraOpticsSpec, CutFramePlan, DefectTrace
from koma_h3.critic.alignment_audit import audit_step_cache_lipsync_drift, audit_upscale_frame_alignment
from koma_h3.critic.eval_flywheel import (
    cohens_kappa_with_ci95,
    deduplicate_correlated_judges,
    gate_judge_by_defect_type,
    select_pass_audit_sample,
)
from koma_h3.harness import conformal_calibrator
from koma_h3.harness.surgical_repair import (
    BoundedRepairExecutor,
    DEFECT_TO_REPAIR_ACTION,
    FORBIDDEN_REPAIR_ACTIONS,
)
from koma_h3.runtime.backend_registry import build_backend_workflow
from koma_h3.timing.audio_beat_tracker import (
    align_cuts_to_downbeats,
    audit_music_continuity_silences,
    detect_music_energy_events,
)
from koma_h3.timing.temporal_grid import (
    RationalCutFramePlan,
    build_choreography_timeline,
    plan_bpm_cuts,
    plan_cuts,
)
from koma_h3.timing.timeline_ledger import verify_cut_frame_identities
from koma_h3.runtime.h3 import validate_workflow_json
from koma_h3.runtime.ltx_graph import validate_ltx_decoded_frames
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots
from koma_h3.wish_brain._shot_director_types import resolve_studio_clean_profile, sanitize_negative_space_prompt
from koma_h3.wish_brain._story_room_models import CognitiveBeat, EditorialAuditReport, StoryScript

_BANNED_TOP_LEVEL = frozenset({"torch", "diffusers", "cv2", "onnxruntime", "transformers"})

_WAVE_H_FILES: tuple[str, ...] = (
    "koma_h3/runtime/ltx_graph.py",
    "koma_h3/timing/temporal_grid.py",
    "koma_h3/wish_brain/_shot_director_planner.py",
    "koma_h3/critic/gate_runner.py",
    "koma_h3/critic/eval_flywheel.py",
    "koma_h3/harness/conformal_calibrator.py",
    "koma_h3/harness/surgical_repair.py",
    "tests/test_wave_h_community_audits.py",
)


def _find_node_id(wf: dict, class_type: str) -> str:
    for nid, node in wf.items():
        if node["class_type"] == class_type:
            return nid
    raise AssertionError(f"missing {class_type}")


def _assert_ltx_save_chain(wf: dict, *, keep: int, planned: int) -> None:
    """Verify @John6666 SaveVideo -> CreateVideo -> [ImageFromBatch ->] VAEDecodeTiled graph."""
    save_id = _find_node_id(wf, "SaveVideo")
    create_id = _find_node_id(wf, "CreateVideo")
    decode_id = _find_node_id(wf, "VAEDecodeTiled")
    latent_id = _find_node_id(wf, "EmptyLTXVLatentVideo")

    assert wf[latent_id]["inputs"]["length"] == planned, (
        f"latent length {wf[latent_id]['inputs']['length']} != {planned}"
    )
    assert wf[save_id]["inputs"]["video"] == [create_id, 0], "SaveVideo must read CreateVideo[0]"

    if keep < planned:
        trim_id = _find_node_id(wf, "ImageFromBatch")
        assert wf[create_id]["inputs"]["images"] == [trim_id, 0], (
            "CreateVideo must read ImageFromBatch[0] when keep < planned (bypassed trim!)"
        )
        trim_inputs = wf[trim_id]["inputs"]
        assert trim_inputs["image"] == [decode_id, 0], "ImageFromBatch must read VAEDecodeTiled[0]"
        assert trim_inputs["batch_index"] == 0, f"batch_index must be 0, got {trim_inputs['batch_index']}"
        assert trim_inputs["length"] == keep, f"trim length must be {keep}, got {trim_inputs['length']}"
    else:
        assert all(n["class_type"] != "ImageFromBatch" for n in wf.values()), (
            "ImageFromBatch should be omitted when keep == planned"
        )
        assert wf[create_id]["inputs"]["images"] == [decode_id, 0], (
            "CreateVideo must read VAEDecodeTiled[0] directly when keep == planned"
        )


def _dummy_story_script(num_beats: int = 3) -> StoryScript:
    beats = tuple(
        CognitiveBeat(
            index=i,
            block_index=i,
            role="cold_open" if i == 0 else ("payoff" if i == num_beats - 1 else "setup"),
            cognitive_stage="hook" if i == 0 else "turn",
            summary=f"beat {i} summary",
            visual_action=f"beat {i} ceramic bottle with typography title logo on matte desk",
            setting_anchor="quiet studio table",
            duration_s=3.0,
            is_climax=(i == num_beats - 1),
            active_props=("ceramic bottle",),
        )
        for i in range(num_beats)
    )
    return StoryScript(
        title="Studio Test",
        logline="A ceramic bottle catches afternoon light.",
        theme_thesis="Simplicity holds focus.",
        archetype="tactile_object_subtext",
        single_climax_beat_idx=max(0, num_beats - 1),
        cognitive_arc=tuple(b.cognitive_stage for b in beats),
        setup_payoffs=(),
        beats=beats,
        dialogue_turns=(),
        active_props=("ceramic bottle",),
        editorial_audit=EditorialAuditReport(),
        compressed_brief="Studio ceramic bottle macro study.",
        writer_kind="test_stub",
    )


class TestJohn6666LtxAndCutPlanning(unittest.TestCase):
    def test_validate_ltx_decoded_frames_plan_diagnostics(self) -> None:
        ok = validate_ltx_decoded_frames(101, 105, 105)
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["keep_frames"], 101)
        self.assertFalse(ok["planned_mismatch"])
        self.assertEqual(ok["plan_delta"], 0)

        short_vs_plan_ok_vs_req = validate_ltx_decoded_frames(101, 105, 101)
        self.assertEqual(short_vs_plan_ok_vs_req["status"], "ok")
        self.assertEqual(short_vs_plan_ok_vs_req["keep_frames"], 101)
        self.assertTrue(short_vs_plan_ok_vs_req["planned_mismatch"])
        self.assertEqual(short_vs_plan_ok_vs_req["plan_delta"], -4)

        short_both = validate_ltx_decoded_frames(101, 105, 97)
        self.assertEqual(short_both["status"], "short_output")
        self.assertEqual(short_both["keep_frames"], 97)
        self.assertTrue(short_both["planned_mismatch"])
        self.assertEqual(short_both["plan_delta"], -8)

        over = validate_ltx_decoded_frames(101, 105, 106)
        self.assertEqual(over["status"], "ok")
        self.assertEqual(over["keep_frames"], 101)
        self.assertTrue(over["planned_mismatch"])
        self.assertEqual(over["plan_delta"], 1)

        p192_ok = validate_ltx_decoded_frames(192, 193, 193)
        self.assertEqual((p192_ok["status"], p192_ok["keep_frames"], p192_ok["planned_mismatch"], p192_ok["plan_delta"]), ("ok", 192, False, 0))
        p192_short = validate_ltx_decoded_frames(192, 193, 185)
        self.assertEqual((p192_short["status"], p192_short["keep_frames"], p192_short["planned_mismatch"], p192_short["plan_delta"]), ("short_output", 185, True, -8))
        json.dumps(short_both, allow_nan=False)

    def test_ltx_connection_graph_regression_and_mutations(self) -> None:
        for keep, planned in ((101, 105), (192, 193)):
            wf_keep = build_backend_workflow("ltx_video", None, "quiet harbor", frames=keep)
            self.assertEqual(validate_workflow_json(wf_keep), [])
            _assert_ltx_save_chain(wf_keep, keep=keep, planned=planned)

            wf_explicit = build_backend_workflow(
                "ltx_video", None, "quiet harbor", frames=planned, requested_frames=keep
            )
            self.assertEqual(validate_workflow_json(wf_explicit), [])
            _assert_ltx_save_chain(wf_explicit, keep=keep, planned=planned)

            wf_planned = build_backend_workflow("ltx_video", None, "quiet harbor", frames=planned)
            self.assertEqual(validate_workflow_json(wf_planned), [])
            _assert_ltx_save_chain(wf_planned, keep=planned, planned=planned)

            # Mutation 1: bypass ImageFromBatch so CreateVideo reads VAEDecodeTiled directly.
            bypassed = json.loads(json.dumps(wf_keep, allow_nan=False))
            create_id = _find_node_id(bypassed, "CreateVideo")
            decode_id = _find_node_id(bypassed, "VAEDecodeTiled")
            bypassed[create_id]["inputs"]["images"] = [decode_id, 0]
            with self.assertRaisesRegex(AssertionError, "bypassed trim"):
                _assert_ltx_save_chain(bypassed, keep=keep, planned=planned)

            # Mutation 2: shift ImageFromBatch.batch_index from 0 to 1.
            shifted = json.loads(json.dumps(wf_keep, allow_nan=False))
            trim_id = _find_node_id(shifted, "ImageFromBatch")
            shifted[trim_id]["inputs"]["batch_index"] = 1
            with self.assertRaisesRegex(AssertionError, "batch_index"):
                _assert_ltx_save_chain(shifted, keep=keep, planned=planned)

    def test_rational_delivery_fps_preserved(self) -> None:
        ntsc = Fraction(24000, 1001)
        plans = plan_cuts([0, 1, 2, 3], ntsc, 8)
        for p in plans:
            self.assertIsInstance(p, CutFramePlan)
            self.assertIsInstance(p, RationalCutFramePlan)
            self.assertIsInstance(p.delivery_fps, Fraction)
            self.assertEqual(p.delivery_fps, ntsc)
            d = p.to_dict()
            self.assertEqual(d["delivery_fps_rational"], "24000/1001")
            json.dumps(d, allow_nan=False)

        from_str = plan_cuts([0, 1, 2], "24000/1001", 4)
        self.assertEqual(from_str[0].delivery_fps, ntsc)

        int_plans = plan_bpm_cuts(120, 4, fps=24, stride=4)
        self.assertIsInstance(int_plans[0].delivery_fps, Fraction)
        self.assertEqual(int_plans[0].delivery_fps, Fraction(24, 1))
        self.assertEqual(int_plans[0].delivery_fps, 24.0)

        rows = build_choreography_timeline(BeatGridSpec(bpm=120.0), plan_bpm_cuts(120, 3, fps=ntsc, stride=4))
        self.assertEqual(len(rows), 3)
        json.dumps(rows, allow_nan=False)

    def test_verify_cut_frame_identities(self) -> None:
        plans = plan_cuts([0, 1, 2], 4, 4)  # two shots of 4 frames each (total 8)
        clean = verify_cut_frame_identities(list(range(8)), plans)
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["leaked_surplus_indices"], [])
        self.assertEqual(clean["shifted_cuts"], [])

        # Same total frame count, leaked surplus marker in shot 0.
        leaked = verify_cut_frame_identities([0, 1, 2, 1023, 4, 5, 6, 7], plans, surplus_marker=1023)
        self.assertFalse(leaked["passed"])
        self.assertTrue(leaked["count_match"])
        self.assertEqual(leaked["leaked_surplus_indices"], [3])
        self.assertEqual(leaked["leaked_surplus_shots"], [0])

        # Same total frame count, NO surplus marker, mid-timeline cut shift.
        shifted = verify_cut_frame_identities([0, 1, 2, 4, 5, 6, 7, 7], plans)
        self.assertFalse(shifted["passed"])
        self.assertTrue(shifted["count_match"])
        self.assertEqual(shifted["leaked_surplus_indices"], [])
        self.assertGreaterEqual(len(shifted["shifted_cuts"]), 1)

        # Extra leaked frame changes total count.
        extra = verify_cut_frame_identities([0, 1, 2, 3, 1023, 4, 5, 6, 7], plans)
        self.assertFalse(extra["passed"])
        self.assertFalse(extra["count_match"])
        self.assertEqual(extra["leaked_surplus_indices"], [4])

        # Tuple (shot_idx, local_idx) encoding also supported.
        tuples_ok = [(p.shot_index, j) for p in plans for j in range(p.keep_frames)]
        self.assertTrue(verify_cut_frame_identities(tuples_ok, plans)["passed"])
        json.dumps(shifted, allow_nan=False)


class TestMusicEventsSilencesAndAlignment(unittest.TestCase):
    def test_detect_music_energy_events_downbeats_and_drops(self) -> None:
        sr = 16000
        dur_s = 8.0
        n = int(sr * dur_s)
        t = np.arange(n, dtype=np.float64) / float(sr)
        sig = np.zeros(n, dtype=np.float64)

        # Steady harmonic bed 0..4.5s, then sustained break 4.5..6.5s, then resume.
        bed = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
        sig[: int(4.5 * sr)] += bed[: int(4.5 * sr)]
        sig[int(6.5 * sr) :] += bed[int(6.5 * sr) :]

        # Low-frequency 75 Hz kick bursts at 0.5, 1.5, 2.5, 3.5s.
        kick_len = int(0.18 * sr)
        kt = np.arange(kick_len, dtype=np.float64) / float(sr)
        kick = 0.65 * np.sin(2.0 * math.pi * 75.0 * kt) * np.exp(-kt * 10.0)
        for beat_t in (0.5, 1.5, 2.5, 3.5):
            st = int(beat_t * sr)
            sig[st : st + kick_len] += kick

        # Pure high-frequency click at 5.5s (should NOT count as low-freq downbeat).
        click_len = int(0.05 * sr)
        ct = np.arange(click_len, dtype=np.float64) / float(sr)
        sig[int(5.5 * sr) : int(5.5 * sr) + click_len] += 0.5 * np.sin(2.0 * math.pi * 4000.0 * ct)

        res = detect_music_energy_events(sig, sr, step_s=0.25)
        json.dumps(res, allow_nan=False)
        for expected_beat in (0.5, 1.5, 2.5, 3.5):
            self.assertTrue(
                any(abs(b - expected_beat) <= 0.25 for b in res["downbeats_s"]),
                f"missing downbeat near {expected_beat} in {res['downbeats_s']}",
            )
        self.assertFalse(any(abs(b - 5.5) < 0.20 for b in res["downbeats_s"]))
        self.assertTrue(any(4.25 <= d <= 5.0 for d in res["drops_s"]), f"drops={res['drops_s']}")

        empty = detect_music_energy_events(np.zeros(sr * 2, dtype=np.float32), sr)
        self.assertEqual(empty["events"], [])

    def test_audit_music_continuity_silences(self) -> None:
        sr = 8000
        t = np.arange(sr * 4, dtype=np.float64) / float(sr)
        track = 0.3 * np.sin(2.0 * math.pi * 220.0 * t)
        # Mid-track silence 1.0..1.3s (300 ms).
        track[int(1.0 * sr) : int(1.3 * sr)] = 0.0

        fail_res = audit_music_continuity_silences(track, sr, planned_ma_pockets=(), threshold_db=-35.0, min_duration_s=0.08)
        self.assertFalse(fail_res["passed"])
        self.assertEqual(len(fail_res["accidental_silences"]), 1)

        ok_res = audit_music_continuity_silences(
            track, sr, planned_ma_pockets=((1.0, 1.3),), threshold_db=-35.0, min_duration_s=0.08
        )
        self.assertTrue(ok_res["passed"], ok_res)
        self.assertEqual(len(ok_res["planned_silences"]), 1)

        # Partial Ma pocket leaves >80 ms uncovered -> still fails.
        partial = audit_music_continuity_silences(
            track, sr, planned_ma_pockets=((1.0, 1.15),), threshold_db=-35.0, min_duration_s=0.08
        )
        self.assertFalse(partial["passed"])

        # Leading/trailing silence outside active region does not fail.
        padded = np.concatenate([np.zeros(sr // 2), 0.3 * np.sin(2.0 * math.pi * 220.0 * np.arange(sr) / sr), np.zeros(sr // 2)])
        self.assertTrue(audit_music_continuity_silences(padded, sr)["passed"])
        # Completely silent track fails when uncovered.
        self.assertFalse(audit_music_continuity_silences(np.zeros(sr), sr)["passed"])
        json.dumps(fail_res, allow_nan=False)

    def test_align_cuts_to_downbeats(self) -> None:
        ok = align_cuts_to_downbeats([0.505, 1.492, 2.510], [0.5, 1.5, 2.5], max_error_ms=20.0)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["snapped_cut_times_s"], [0.5, 1.5, 2.5])

        bad = align_cuts_to_downbeats([0.500, 1.545], [0.5, 1.5], max_error_ms=20.0)
        self.assertFalse(bad["passed"])
        self.assertEqual(len(bad["misaligned_cuts"]), 1)
        self.assertAlmostEqual(bad["worst_error_ms"], 45.0, places=2)

        no_beats = align_cuts_to_downbeats([1.0], [])
        self.assertFalse(no_beats["passed"])
        json.dumps(bad, allow_nan=False)


class TestCriticUpscaleAndStepCacheAudits(unittest.TestCase):
    def _make_moving_frames(self, n: int = 8, h: int = 72, w: int = 128) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        frames = np.zeros((n, h, w, 3), dtype=np.float32)
        for i in range(n):
            cx = 20.0 + i * 11.0
            cy = 22.0 + (i % 3) * 14.0
            blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 10.0 ** 2))
            stripe = 0.25 * (0.5 + 0.5 * np.sin(0.18 * xx + i * 0.7))
            frames[i, ..., 0] = np.clip(0.1 + 0.75 * blob + stripe, 0.0, 1.0)
            frames[i, ..., 1] = np.clip(0.1 + 0.45 * blob + 0.5 * stripe, 0.0, 1.0)
            frames[i, ..., 2] = np.clip(0.15 + 0.25 * (1.0 - blob), 0.0, 1.0)
        return frames

    def test_audit_upscale_frame_alignment(self) -> None:
        src = self._make_moving_frames(8, 72, 128)
        up = np.repeat(np.repeat(src, 2, axis=1), 2, axis=2)  # 144x256 clean 2x upscale
        ok = audit_upscale_frame_alignment(src, up, grid_w=64, grid_h=36)
        self.assertTrue(ok["passed"], ok)
        self.assertGreater(ok["min_correlation"], 0.99)
        self.assertTrue(ok["count_match"])

        # Frame drop changes count -> fails.
        dropped = audit_upscale_frame_alignment(src, up[:-1])
        self.assertFalse(dropped["passed"])
        self.assertFalse(dropped["count_match"])
        self.assertEqual(dropped["frame_delta"], -1)

        # Frame shift with SAME count -> fails and detects offset.
        shifted_up = np.concatenate([up[1:], up[-1:]], axis=0)
        shifted = audit_upscale_frame_alignment(src, shifted_up)
        self.assertFalse(shifted["passed"])
        self.assertTrue(shifted["count_match"])
        self.assertGreaterEqual(len(shifted["low_correlation_indices"]), 1)
        self.assertGreaterEqual(len(shifted["shifted_indices"]), 1)
        self.assertEqual(shifted["shifted_indices"][0]["offset"], 1)

        # Flat equal vs flat mismatched.
        self.assertTrue(audit_upscale_frame_alignment(np.full((3, 16, 16, 3), 0.5), np.full((3, 32, 32, 3), 0.5))["passed"])
        self.assertFalse(audit_upscale_frame_alignment(np.full((3, 16, 16, 3), 0.1), np.full((3, 32, 32, 3), 0.9))["passed"])
        json.dumps(shifted, allow_nan=False)

    def test_audit_step_cache_lipsync_drift(self) -> None:
        t = np.arange(48, dtype=np.float64)
        audio = 0.5 + 0.45 * np.sin(2.0 * math.pi * t / 12.0) * np.exp(-((t - 24.0) ** 2) / 300.0)
        ref_mouth = audio.copy()
        cached_ok = audio + 0.02 * np.cos(t)
        ok = audit_step_cache_lipsync_drift(ref_mouth, cached_ok, audio, fps=24.0)
        self.assertTrue(ok["passed"], ok)
        self.assertEqual(ok["defect_code"], "")

        # Delay mouth curve by 2 frames (~83.3 ms @ 24 fps) while audio stays untouched.
        cached_shifted = np.concatenate([np.full(2, ref_mouth[0]), ref_mouth[:-2]])
        bad = audit_step_cache_lipsync_drift(ref_mouth, cached_shifted, audio, fps=24.0)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["defect_code"], "audio_flat_or_lip_drift")
        self.assertEqual(bad["cache_vs_ref_lag_frames"], 2)
        self.assertAlmostEqual(bad["cache_vs_ref_lag_ms"], 83.3333, delta=0.1)

        # Collapsed flat cached mouth curve fails.
        collapsed = audit_step_cache_lipsync_drift(ref_mouth, np.zeros_like(ref_mouth), audio, fps=24.0)
        self.assertFalse(collapsed["passed"])
        # Both silent equal passes.
        self.assertTrue(audit_step_cache_lipsync_drift(np.zeros(12), np.zeros(12), np.zeros(12))["passed"])
        json.dumps(bad, allow_nan=False)


class TestShotDirectorCleanModeAndNegativeSpace(unittest.TestCase):
    def test_sanitize_negative_space_prompt(self) -> None:
        raw = "Minimal ceramic bottle with bold typography, title card, text space, logo, and fine texture."
        clean = sanitize_negative_space_prompt(raw)
        self.assertIn("Zero overlaid text.", clean)
        self.assertIn("texture", clean)
        for leak in ("typography", "title", "text space", "logo"):
            self.assertNotIn(leak, clean.lower())
        # Idempotent.
        self.assertEqual(sanitize_negative_space_prompt(clean), clean)
        self.assertEqual(sanitize_negative_space_prompt(""), "Zero overlaid text.")

    def test_studio_clean_shot_mode(self) -> None:
        script = _dummy_story_script(num_beats=4)
        shots = plan_directorial_shots(
            None,
            script,
            shot_mode="studio_clean",
            reference_sheets=("sheet_a.png", "sheet_b.png", "sheet_c.png"),
        )
        self.assertEqual(len(shots), 1)
        hero = shots[0]
        self.assertEqual(hero.shot_mode, "studio_clean")
        self.assertTrue(hero.skip_action_lora)
        self.assertEqual(hero.reference_sheets, ("sheet_a.png", "sheet_b.png"))
        self.assertIn("Zero overlaid text.", hero.staging.midground_action)
        d = hero.to_dict()
        self.assertEqual(d["shot_mode"], "studio_clean")
        self.assertTrue(d["skip_action_lora"])
        json.dumps(d, allow_nan=False)

        # Narrative mode stays backward compatible without new keys.
        nar = plan_directorial_shots(None, script)
        self.assertEqual(len(nar), 4)
        self.assertNotIn("shot_mode", nar[0].to_dict())

        prof = resolve_studio_clean_profile(("r1.png", "r2.png", "r3.png"), max_references=2)
        self.assertTrue(prof["skip_multi_cut_action_lora"])
        self.assertTrue(prof["skip_fight_rules"])
        self.assertEqual(prof["reference_sheets"], ["r1.png", "r2.png"])
        self.assertTrue(prof["references_truncated"])
        with self.assertRaises(ValueError):
            resolve_studio_clean_profile(("r1.png",), max_references=3)
        with self.assertRaises(ValueError):
            plan_directorial_shots(None, script, shot_mode="fight_mode")


class TestEvalFlywheelAndJudgePanel(unittest.TestCase):
    def test_reexports_in_conformal_calibrator(self) -> None:
        self.assertIs(conformal_calibrator.select_pass_audit_sample, select_pass_audit_sample)
        self.assertIs(conformal_calibrator.cohens_kappa_with_ci95, cohens_kappa_with_ci95)
        self.assertIs(conformal_calibrator.gate_judge_by_defect_type, gate_judge_by_defect_type)
        self.assertIs(conformal_calibrator.deduplicate_correlated_judges, deduplicate_correlated_judges)

    def test_select_pass_audit_sample(self) -> None:
        clips = [f"clip_{i:03d}" for i in range(100)]
        s1 = select_pass_audit_sample(clips, rate=0.10, seed=42)
        s2 = select_pass_audit_sample(list(reversed(clips)) + ["clip_001"], rate=0.10, seed=42)
        self.assertEqual(len(s1), 10)
        self.assertEqual(s1, s2)
        self.assertEqual(select_pass_audit_sample(clips, rate=0.0, seed=42), [])
        self.assertEqual(len(select_pass_audit_sample(clips, rate=1.0, seed=42)), 100)
        with self.assertRaises(ValueError):
            select_pass_audit_sample(clips, rate=1.5)

    def test_cohens_kappa_with_ci95(self) -> None:
        # Balanced n=100: TP=43, TN=42, FP=8, FN=7 -> p_o=0.85, p_e=0.50, kappa=0.70, half-width ~ 0.14.
        y_true = [True] * 50 + [False] * 50
        y_pred = [True] * 43 + [False] * 7 + [False] * 42 + [True] * 8
        res = cohens_kappa_with_ci95(y_true, y_pred)
        self.assertAlmostEqual(res["kappa"], 0.70, delta=0.01)
        self.assertAlmostEqual(res["ci95_half_width"], 0.14, delta=0.02)
        self.assertAlmostEqual(res["false_reject_rate"], 0.14, delta=0.01)
        self.assertLessEqual(res["ci95_low"], res["kappa"])
        self.assertGreaterEqual(res["ci95_high"], res["kappa"])
        json.dumps(res, allow_nan=False)

    def test_gate_judge_by_defect_type(self) -> None:
        records: list[dict] = []
        # Type A: enough failures (40), high kappa (0.8333), ci95_low > 0.70, low FRR -> enforcing.
        for _ in range(36):
            records.append({"defect_type": "lip_drift", "human_pass": False, "judge_pass": False})
        for _ in range(4):
            records.append({"defect_type": "lip_drift", "human_pass": False, "judge_pass": True})
        for _ in range(56):
            records.append({"defect_type": "lip_drift", "human_pass": True, "judge_pass": True})
        for _ in range(4):
            records.append({"defect_type": "lip_drift", "human_pass": True, "judge_pass": False})

        # Type B: only 5 labeled failures (< 15) -> blocked.
        for _ in range(5):
            records.append({"defect_type": "rare_morph", "human_pass": False, "judge_pass": False})
        for _ in range(20):
            records.append({"defect_type": "rare_morph", "human_pass": True, "judge_pass": True})

        # Type C: enough failures, high FRR (0.30 > 0.15) -> blocked.
        for _ in range(16):
            records.append({"defect_type": "over_strict", "human_pass": False, "judge_pass": False})
        for _ in range(14):
            records.append({"defect_type": "over_strict", "human_pass": True, "judge_pass": True})
        for _ in range(6):
            records.append({"defect_type": "over_strict", "human_pass": True, "judge_pass": False})

        res = gate_judge_by_defect_type(records, min_kappa=0.70, min_labeled_failures=15, max_frr=0.15)
        self.assertEqual(res["enforcing_types"], ["lip_drift"])
        self.assertGreaterEqual(res["defect_types"]["lip_drift"]["ci95_low"], 0.70)
        self.assertEqual(res["blocked_types"], ["over_strict", "rare_morph"])
        self.assertTrue(any("insufficient_labeled_failures" in r for r in res["defect_types"]["rare_morph"]["block_reasons"]))
        self.assertTrue(any("frr_above_max" in r for r in res["defect_types"]["over_strict"]["block_reasons"]))

        # Same confusion-matrix rates at n=50 fail the 95% CI lower-bound gate (ci95_low ~ 0.6768 < 0.70).
        small_lip = (
            [{"defect_type": "lip_drift_small", "human_pass": False, "judge_pass": False}] * 18
            + [{"defect_type": "lip_drift_small", "human_pass": False, "judge_pass": True}] * 2
            + [{"defect_type": "lip_drift_small", "human_pass": True, "judge_pass": True}] * 28
            + [{"defect_type": "lip_drift_small", "human_pass": True, "judge_pass": False}] * 2
        )
        small_res = gate_judge_by_defect_type(small_lip, min_kappa=0.70, min_labeled_failures=15, max_frr=0.15)
        self.assertEqual(small_res["enforcing_types"], [])
        self.assertEqual(small_res["blocked_types"], ["lip_drift_small"])
        self.assertLess(small_res["defect_types"]["lip_drift_small"]["ci95_low"], 0.70)
        self.assertTrue(
            any("kappa_ci95_low_below_min" in r for r in small_res["defect_types"]["lip_drift_small"]["block_reasons"])
        )
        json.dumps(res, allow_nan=False)

    def test_deduplicate_correlated_judges(self) -> None:
        humans = [True] * 50 + [False] * 50
        # Judge A and B are identical mediocre clones (agree with humans 74%, with each other 100%).
        j_a = [True] * 37 + [False] * 13 + [False] * 37 + [True] * 13
        j_b = list(j_a)
        # Judge C makes independent errors on disjoint indices (80% human agreement, ~54% agreement with A/B).
        j_c = [False] * 10 + [True] * 40 + [True] * 10 + [False] * 40

        res = deduplicate_correlated_judges({"judge_a": j_a, "judge_b": j_b, "judge_c": j_c}, humans)
        self.assertEqual(res["effective_vote_count"], 2.0)
        self.assertEqual(res["effective_weights"]["judge_a"], 0.5)
        self.assertEqual(res["effective_weights"]["judge_b"], 0.5)
        self.assertEqual(res["effective_weights"]["judge_c"], 1.0)
        self.assertEqual(len(res["redundant_pairs"]), 1)
        json.dumps(res, allow_nan=False)

        # Two strong judges agreeing with humans (95% each) and making disjoint errors stay independent.
        strong_1 = [True] * 48 + [False] * 2 + [False] * 47 + [True] * 3
        strong_2 = [False] * 3 + [True] * 47 + [True] * 2 + [False] * 48
        indep = deduplicate_correlated_judges({"s1": strong_1, "s2": strong_2}, humans)
        self.assertEqual(indep["effective_vote_count"], 2.0)
        self.assertEqual(indep["effective_weights"], {"s1": 1.0, "s2": 1.0})


class TestBoundedRepairExecutor(unittest.TestCase):
    def _trace(self, code: str, block_id: str = "b01") -> DefectTrace:
        return DefectTrace(
            defect_code=code,
            gate="G2_visual_physics",
            subcode=code,
            severity="high",
            metric_name=code,
            observed=1.0,
            threshold=0.0,
            message=f"{code} on {block_id}",
            block_id=block_id,
        )

    def test_single_variable_repair_resolves_within_caps(self) -> None:
        executor = BoundedRepairExecutor(max_attempts_per_defect=2, max_total_repairs=4)
        traces = [self._trace("seam_color_jump"), self._trace("truncated_vo")]
        planned = executor.plan_repairs(traces)
        self.assertEqual([d.action for d in planned], ["regenerate_voice_first", "expand_add_guide_bridge_and_normalize"])
        seen: list[tuple[str, int]] = []

        def repair_fn(directive, attempt: int):
            self.assertNotIn(directive.action, FORBIDDEN_REPAIR_ACTIONS)
            self.assertEqual(directive.action, DEFECT_TO_REPAIR_ACTION[directive.defect_code])
            seen.append((directive.defect_code, attempt))
            return attempt == 2 if directive.defect_code == "truncated_vo" else True

        report = executor.run(traces, repair_fn)
        self.assertTrue(report["resolved_all"])
        self.assertEqual(report["total_repairs"], 3)
        self.assertEqual(seen, [("truncated_vo", 1), ("truncated_vo", 2), ("seam_color_jump", 1)])
        self.assertEqual(report["escalations"], [])
        json.dumps(report, allow_nan=False)

    def test_per_defect_and_total_caps_and_error_handling(self) -> None:
        executor = BoundedRepairExecutor(max_attempts_per_defect=2, max_total_repairs=4)
        traces = [
            self._trace("cliche_slop"),
            self._trace("dead_freeze_motion"),
            self._trace("seam_color_jump"),
        ]
        calls: list[tuple[str, int]] = []

        def always_fail(directive, attempt: int):
            calls.append((directive.defect_code, attempt))
            if directive.defect_code == "dead_freeze_motion":
                raise RuntimeError("mock GPU OOM")
            return False

        report = executor.run(traces, always_fail)
        self.assertFalse(report["resolved_all"])
        self.assertTrue(report["total_budget_exhausted"])
        self.assertEqual(report["total_repairs"], 4)
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(report["escalations"]), 3)
        esc_by_code = {e["defect_code"]: e for e in report["escalations"]}
        self.assertEqual(esc_by_code["cliche_slop"]["escalation"], "concept_rediverge")
        self.assertEqual(esc_by_code["cliche_slop"]["reason"], "max_attempts_per_defect_reached")
        self.assertIn("RuntimeError", esc_by_code["dead_freeze_motion"]["last_error"])
        self.assertEqual(esc_by_code["seam_color_jump"]["attempts_used"], 0)
        self.assertEqual(esc_by_code["seam_color_jump"]["reason"], "max_total_repairs_reached")
        json.dumps(report, allow_nan=False)


class TestWaveHHygiene(unittest.TestCase):
    def test_utf8_lf_no_banned_imports_and_allow_nan_false(self) -> None:
        for rel in _WAVE_H_FILES:
            path = REPO_ROOT / rel
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CR in {rel}")
            tree = ast.parse(raw.decode("utf-8"), filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or "").split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {node.module}")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                    and node.func.attr in ("dump", "dumps")
                ):
                    guarded = any(
                        kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                        for kw in node.keywords
                    )
                    self.assertTrue(guarded, f"{rel}:{node.lineno} json.{node.func.attr} lacks allow_nan=False")

    def test_clean_subprocess_import_has_no_heavy_modules(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.runtime.ltx_graph, koma_h3.timing.temporal_grid, "
            "koma_h3.wish_brain._shot_director_planner, koma_h3.critic.gate_runner, "
            "koma_h3.critic.eval_flywheel, koma_h3.harness.conformal_calibrator, "
            "koma_h3.harness.surgical_repair; "
            "bad = [m for m in ('torch', 'diffusers', 'cv2', 'onnxruntime', 'transformers') if m in sys.modules]; "
            "assert not bad, bad; print('WAVE_H_CLEAN_IMPORT')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("WAVE_H_CLEAN_IMPORT", proc.stdout)


if __name__ == "__main__":
    unittest.main()
