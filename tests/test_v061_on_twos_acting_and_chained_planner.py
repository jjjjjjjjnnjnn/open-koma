# SPDX-License-Identifier: Apache-2.0
"""Offline CPU-only unit tests for v0.6.1 on-2s acting audit, chained window planner, session barriers, and ledger QA."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from koma_h3.v3 import (
    ChainedWindowSpec,
    ShotNodeV3,
    adapt_h3_ref_markers_for_comfyui,
    audit_cel_ping_pong_vs_limited_cadence,
    audit_shot_acting_and_motion,
    build_chained_edit_timeline_plan,
    classify_on_twos_cadence,
    plan_chained_h3_windows,
    plan_comfyui_multi_model_session,
    validate_continuity_ledger,
)
from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
from koma_h3.v3.qa.continuity_edit_gate import audit_edit_timeline_continuity
from scripts.open_koma_qa import main as qa_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_moving_frames(shifts: list[int], *, h: int = 36, w: int = 64, bg: int = 30) -> np.ndarray:
    """Create crisp horizontal-moving block frames [T, H, W, 3] in uint8."""
    frames = np.full((len(shifts), h, w, 3), bg, dtype=np.uint8)
    for t, sx in enumerate(shifts):
        x0 = max(0, min(w - 14, sx))
        frames[t, 8:28, x0:x0 + 14, :] = 220
        frames[t, 12:24, x0 + 3:x0 + 11, 0] = 60
    return frames


class TestV061ZeroHeavyImports(unittest.TestCase):
    def test_zero_top_level_heavy_imports(self) -> None:
        code = (
            "import sys;"
            "import koma_h3.v3.design.cadence_and_seam;"
            "import koma_h3.v3.engines.chained_window_planner;"
            "import koma_h3.v3.engines.h3_adapter;"
            "import koma_h3.v3.continuity.release_audit_v3;"
            "bad=[m for m in ('numpy','cv2','torch') if m in sys.modules];"
            "assert not bad, f'heavy imports loaded: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestV061OnTwosAndPingPong(unittest.TestCase):
    def test_monotonic_on_twos_cel_vs_ping_pong_vs_noisy_hold(self) -> None:
        # Monotonic on-2s pan: [0, 0, 4, 4, 8, 8, ...] -> d1 alternates 0 / ~large, d2 steady.
        shifts_on2 = [4 * (i // 2) for i in range(28)]
        # Make block wide/tall enough that mean |d1| across frame >= 3.0 on moving steps.
        frames_on2 = _make_moving_frames(shifts_on2, h=24, w=48)
        frames_on2[:, 2:22, :, :] = np.where(frames_on2[:, 2:22, :, :] > 100, 240, 20)
        res_on2 = audit_cel_ping_pong_vs_limited_cadence(frames_on2, fps=24.0)
        self.assertTrue(res_on2["passed"])
        self.assertEqual(res_on2["cadence_class"], "cel_limited_monotonic")
        self.assertTrue(res_on2["is_intentional_limited_cel"])
        self.assertFalse(res_on2["is_judder_glitch"])
        self.assertFalse(res_on2["ping_pong_judder_detected"])
        self.assertGreaterEqual(res_on2["min_window_skip_ratio"], 0.99)
        self.assertLessEqual(res_on2["hold_noise_median_255"], 0.01)

        # Float [0, 1] scaling parity and 3D grayscale input support.
        res_f32 = audit_cel_ping_pong_vs_limited_cadence(frames_on2.astype(np.float32) / 255.0, fps=24.0)
        self.assertEqual(res_f32["cadence_class"], "cel_limited_monotonic")
        res_3d = audit_cel_ping_pong_vs_limited_cadence(frames_on2[..., 0], fps=24.0)
        self.assertEqual(res_3d["cadence_class"], "cel_limited_monotonic")

        # True 2-frame ping-pong (A, B, A, B, ...).
        frames_pp = _make_moving_frames([2 if i % 2 == 0 else 18 for i in range(28)], h=24, w=48)
        res_pp = audit_cel_ping_pong_vs_limited_cadence(frames_pp, fps=24.0)
        self.assertFalse(res_pp["passed"])
        self.assertEqual(res_pp["cadence_class"], "ping_pong_judder")
        self.assertTrue(res_pp["is_judder_glitch"])
        self.assertTrue(res_pp["ping_pong_judder_detected"])
        self.assertTrue(len(res_pp["ping_pong_frames"]) >= 1)

        # Single popped-and-returned reversal glitch inside a smooth monotonic shot.
        swap_shifts = [i for i in range(28)]
        swap_shifts[10] = 24
        res_swap = audit_cel_ping_pong_vs_limited_cadence(_make_moving_frames(swap_shifts, h=24, w=48), fps=24.0)
        self.assertFalse(res_swap["passed"])
        self.assertEqual(res_swap["cadence_class"], "ping_pong_judder")
        self.assertTrue(len(res_swap["ping_pong_frames"]) >= 1)

        # Asymmetric sawtooth reversal (+14, -4, +14, -4): ping_pong_frames empty, caught via min_window_skip_ratio < 0.72.
        vals = [0.0]
        for i in range(18):
            vals.append(vals[-1] + (14.0 if i % 2 == 0 else -4.0))
        sawtooth = np.stack([np.full((16, 16, 3), v, dtype=np.uint8) for v in vals])
        res_saw = audit_cel_ping_pong_vs_limited_cadence(sawtooth, fps=24.0)
        self.assertFalse(res_saw["passed"])
        self.assertEqual(res_saw["cadence_class"], "ping_pong_judder")
        self.assertTrue(res_saw["ping_pong_judder_detected"])
        self.assertEqual(res_saw["ping_pong_frames"], [])
        self.assertLess(res_saw["min_window_skip_ratio"], 0.72)

        # Noisy hold judder: monotonic skip >= 0.72, zero reversal, hold drift > 1.25.
        noisy_on2 = frames_on2.copy().astype(np.int16)
        for i in range(len(noisy_on2)):
            noisy_on2[i] = np.clip(noisy_on2[i] + 2 * ((i + 1) // 2), 0, 255)
        res_noisy = audit_cel_ping_pong_vs_limited_cadence(noisy_on2.astype(np.uint8), fps=24.0)
        self.assertFalse(res_noisy["passed"])
        self.assertEqual(res_noisy["cadence_class"], "noisy_hold_judder")
        self.assertTrue(res_noisy["is_judder_glitch"])
        self.assertGreater(res_noisy["hold_noise_median_255"], 1.25)

        # Fallback fail-closed: 5f [6.0, 1.5, 6.2, 1.6] and irregular step glitch -> is_judder_glitch=True.
        v5 = [0.0, 6.0, 7.5, 13.7, 15.3]
        f5 = np.stack([np.full((12, 12, 3), v, dtype=np.uint8) for v in v5])
        res_5f = audit_cel_ping_pong_vs_limited_cadence(f5, fps=24.0)
        self.assertFalse(res_5f["passed"])
        self.assertTrue(res_5f["is_judder_glitch"])
        self.assertEqual(res_5f["cadence_class"], "irregular_stutter_glitch")

        virr = [0.0]
        for step in (1.0, 4.0, 1.0, 5.0, 1.0, 4.0):
            virr.append(virr[-1] + step)
        firr = np.stack([np.full((12, 12, 3), v, dtype=np.uint8) for v in virr])
        res_irr = audit_cel_ping_pong_vs_limited_cadence(firr, fps=24.0)
        self.assertFalse(res_irr["passed"])
        self.assertTrue(res_irr["is_judder_glitch"])
        self.assertEqual(res_irr["cadence_class"], "irregular_stutter_glitch")

        # Static hold & continuous on-1s delegates cleanly to unchanged classify_on_twos_cadence.
        still = np.full((12, 16, 16, 3), 80, dtype=np.uint8)
        self.assertEqual(audit_cel_ping_pong_vs_limited_cadence(still)["cadence_class"], "static_hold")
        self.assertEqual(classify_on_twos_cadence(still)["cadence_class"], "static_hold")

    def test_audit_cel_validation_errors(self) -> None:
        ok = _make_moving_frames([0, 2, 4, 6, 8], h=12, w=20)
        with self.assertRaises(ValueError):
            audit_cel_ping_pong_vs_limited_cadence(ok, fps=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_cel_ping_pong_vs_limited_cadence(ok, fps=0.0)
        with self.assertRaises(ValueError):
            audit_cel_ping_pong_vs_limited_cadence(ok, min_skip_ratio=float("nan"))
        with self.assertRaises(ValueError):
            audit_cel_ping_pong_vs_limited_cadence(ok, ping_pong_cos_max=-1.5)
        with self.assertRaises(ValueError):
            audit_cel_ping_pong_vs_limited_cadence(ok[:4])
        with self.assertRaises(ValueError):
            audit_cel_ping_pong_vs_limited_cadence(np.zeros((6, 8, 8, 2), dtype=np.uint8))
        bad_nan = ok.astype(np.float32)
        bad_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            audit_cel_ping_pong_vs_limited_cadence(bad_nan)
        with self.assertRaises(ValueError):
            audit_cel_ping_pong_vs_limited_cadence(np.zeros((6, 8, 8, 3), dtype=bool))

    def test_audit_shot_acting_and_motion_on_twos_wiring(self) -> None:
        # Build 30-frame monotonic on-2s pan that triggers alternating 8-step window.
        shifts = [2 * (i // 2) for i in range(30)]
        clip_on2 = _make_moving_frames(shifts, h=36, w=64)
        # Ensure strong step magnitude >= 3.0 on moving frames.
        for i, sx in enumerate(shifts):
            clip_on2[i] = 20
            x0 = sx % 40
            clip_on2[i, 2:34, x0:x0 + 20, :] = 240

        default_rep = audit_shot_acting_and_motion(clip_on2, fps=24.0, check_ken_burns_zoom=False)
        self.assertIn("stutter_2frame_judder", default_rep["defects"])

        opt_in_rep = audit_shot_acting_and_motion(
            clip_on2, fps=24.0, check_ken_burns_zoom=False, allow_on_twos_cadence=True,
        )
        self.assertNotIn("stutter_2frame_judder", opt_in_rep["defects"])
        self.assertEqual(opt_in_rep["cadence_class"], "cel_limited_monotonic")
        self.assertFalse(opt_in_rep["ping_pong_judder_detected"])

        # Ping-pong clip MUST still fail even when allow_on_twos_cadence=True.
        clip_pp = _make_moving_frames([2 if i % 2 == 0 else 28 for i in range(30)], h=36, w=64)
        pp_rep = audit_shot_acting_and_motion(
            clip_pp, fps=24.0, check_ken_burns_zoom=False, allow_on_twos_cadence=True,
        )
        self.assertIn("stutter_2frame_judder", pp_rep["defects"])
        self.assertEqual(pp_rep["cadence_class"], "ping_pong_judder")
        self.assertTrue(pp_rep["ping_pong_judder_detected"])

        # Noisy-hold clip MUST fail even when allow_on_twos_cadence=True.
        clip_noisy = clip_on2.copy().astype(np.int16)
        clip_noisy[1::2] = np.clip(clip_noisy[1::2] + 3, 0, 255)
        nh_rep = audit_shot_acting_and_motion(
            clip_noisy.astype(np.uint8), fps=24.0, check_ken_burns_zoom=False, allow_on_twos_cadence=True,
        )
        self.assertIn("stutter_2frame_judder", nh_rep["defects"])
        self.assertEqual(nh_rep["cadence_class"], "noisy_hold_judder")


class TestV061ChainedWindowPlannerAndMarkers(unittest.TestCase):
    def test_adapt_markers_and_h3_adapter_hook(self) -> None:
        raw = "<Image 1> walks toward <image 2>. <d>Hello<|cutoff|></d>"
        out = adapt_h3_ref_markers_for_comfyui(raw, ref_count=2)
        self.assertEqual(out["prompt"], "<Picture 1> walks toward <Picture 2>. <d>Hello<|cutoff|></d>")
        self.assertEqual(out["slots_referenced"], [1, 2])
        self.assertEqual(out["rewrite_count"], 2)
        self.assertEqual(out["ref_count_validated"], 2)

        back = adapt_h3_ref_markers_for_comfyui(out["prompt"], target_dialect="canonical_image")
        self.assertIn("<Image 1>", back["prompt"])
        self.assertIn("<Image 2>", back["prompt"])

        for bad_prompt, rc in (("<Image 0>", 2), ("<Image 10>", None), ("<Image 3>", 2), ("<Image -1>", 2)):
            with self.assertRaises(ValueError):
                adapt_h3_ref_markers_for_comfyui(bad_prompt, ref_count=rc)
        with self.assertRaises(ValueError):
            adapt_h3_ref_markers_for_comfyui("<Image 1>", ref_count=True)  # type: ignore[arg-type]

        shot = ShotNodeV3(
            shot_id="s_pic",
            beat_role="hook",
            frame_count=73,
            engine_tier="tier_4_pure_diffusion",
            backend_id="minimax_h3_a2",
            clean_visual_prompt="A smiling character stands beside a wooden desk.",
            has_dialogue=True,
            speaker_id="alice",
            dialogue_text="Ready to go.",
        )
        req_default = compile_h3_shot_request(shot, frame0_image="f0.png", region="CN")
        self.assertIn("<Image 1>", req_default["compiled_prompt"])
        req_pic = compile_h3_shot_request(shot, frame0_image="f0.png", region="CN", comfyui_picture_markers=True)
        self.assertIn("<Picture 1>", req_pic["compiled_prompt"])
        self.assertNotIn("<Image 1>", req_pic["compiled_prompt"])
        self.assertEqual(req_pic["compiled_prompt"], req_pic["h3_route"]["compiled_prompt"])
        bad_shot = ShotNodeV3(
            shot_id="s_pic_bad",
            beat_role="hook",
            frame_count=73,
            engine_tier="tier_4_pure_diffusion",
            backend_id="minimax_h3_a2",
            clean_visual_prompt="Character <Image 2> waves at camera.",
        )
        with self.assertRaises(ValueError):
            compile_h3_shot_request(bad_shot, frame0_image="f0.png", region="CN", comfyui_picture_markers=True)
        with self.assertRaises(ValueError):
            compile_h3_shot_request(bad_shot, frame0_image="", region="CN", comfyui_picture_markers=True)

    def test_plan_chained_windows_licensing_cutaway_and_apache(self) -> None:
        with self.assertRaises(PermissionError):
            plan_chained_h3_windows("s1", 2.0, backend_id="minimax_h3_a2", license_policy="apache_only")
        with self.assertRaises(PermissionError):
            plan_chained_h3_windows("s1", 2.0, backend_id="minimax_h3_a2")
        for reg in ("EU", "DE", "UK", "US", "KR"):
            with self.assertRaises(PermissionError):
                plan_chained_h3_windows("s1", 2.0, backend_id="minimax_h3_a2", region=reg)

        cutaway = plan_chained_h3_windows("S02", 0.9167, backend_id="minimax_h3_a2", region="CN", vram_gb=8.0)
        self.assertTrue(cutaway["fast_cutaway_used"])
        self.assertFalse(cutaway["is_chained"])
        self.assertEqual(cutaway["windows"][0]["raw_frames"], 56)
        self.assertEqual(cutaway["total_kept_frames"], 22)
        self.assertEqual(cutaway["estimated_frame_reduction_vs_107f"], round(107 / 56, 3))
        self.assertGreater(cutaway["windows"][0]["trim_start"], 0)
        self.assertEqual(ChainedWindowSpec(**cutaway["windows"][0]).to_dict(), cutaway["windows"][0])

        chained = plan_chained_h3_windows("S01", 128 / 24.0, backend_id="minimax_h3_a2", region="CN", vram_gb=8.0)
        self.assertTrue(chained["is_chained"])
        self.assertEqual(chained["total_kept_frames"], 128)
        self.assertTrue(chained["zero_mid_shot_jump_cut"])
        w0, w1 = chained["windows"]
        self.assertEqual(w0["trim_start"], 0)
        self.assertEqual(w1["trim_start"], 1)
        self.assertIn(f"S01_W0:raw_frame[{w0['handoff_raw_frame_idx']}]", w1["frame0_source"])
        for w in chained["windows"]:
            self.assertIn(w["raw_frames"], (56, 73, 90, 107))
            self.assertGreaterEqual(w["raw_frames"] - w["trim_end_excl"], 24)

        big_h3 = plan_chained_h3_windows("S_big", 110 / 24.0, backend_id="minimax_h3_a2", region="CN", vram_gb=16.0)
        self.assertFalse(big_h3["is_chained"])
        self.assertEqual(big_h3["windows"][0]["raw_frames"], 141)

        wan = plan_chained_h3_windows("W01", 2.0, backend_id="wan22_ti2v_5b", license_policy="apache_only", region="EU", vram_gb=8.0)
        self.assertEqual(wan["license_spdx"], "Apache-2.0")
        self.assertEqual((wan["windows"][0]["raw_frames"] - 1) % 4, 0)
        self.assertLessEqual(wan["windows"][0]["raw_frames"], 81)

        with self.assertRaises(ValueError):
            plan_chained_h3_windows("too_long", 40.0, backend_id="minimax_h3_a2", region="CN", max_windows=2)
        with self.assertRaises(ValueError):
            plan_chained_h3_windows("bad_fps", 2.0, region="CN", fps=25)
        with self.assertRaises(ValueError):
            plan_chained_h3_windows("bad_dur", float("nan"), region="CN")

    def test_end_to_end_plan_to_timeline_preflight_pass(self) -> None:
        plans = [
            plan_chained_h3_windows("S01", 5.3333, backend_id="minimax_h3_a2", region="CN"),
            plan_chained_h3_windows("S02", 0.9167, backend_id="minimax_h3_a2", region="CN"),
            plan_chained_h3_windows("S03", 2.9167, backend_id="minimax_h3_a2", region="CN"),
            plan_chained_h3_windows("S04", 2.6667, backend_id="minimax_h3_a2", region="CN"),
            plan_chained_h3_windows("S05", 3.1667, backend_id="minimax_h3_a2", region="CN"),
            plan_chained_h3_windows("S06", 3.4167, backend_id="minimax_h3_a2", region="CN"),
        ]
        built = build_chained_edit_timeline_plan(plans, act_break_after_shot_id="S03")
        self.assertTrue(built["edit_continuity_preflight"]["passed"])
        re_audit = audit_edit_timeline_continuity(built["timeline"])
        self.assertTrue(re_audit["passed"])
        self.assertEqual(re_audit["bridge_count"], 1)
        self.assertEqual(re_audit["jump_cut_shots"], [])
        with self.assertRaises(ValueError):
            build_chained_edit_timeline_plan(plans, act_break_after_shot_id="S99_TYPO")
        with self.assertRaises(ValueError):
            build_chained_edit_timeline_plan([plans[0], plans[0]])

    def test_comfyui_multi_model_session_barriers_and_guards(self) -> None:
        ok = plan_comfyui_multi_model_session([
            {"stage_id": "t2i", "model_family": "flux", "required_vram_gb": 5.0, "render_origin": "local_rtx5060_q4k", "upscale_pipeline": "esrgan_4x"},
            {"stage_id": "h3_a", "model_family": "minimax_h3", "required_vram_gb": 5.5, "render_origin": "local_rtx5060_q4k", "upscale_pipeline": "esrgan_4x"},
            {"stage_id": "h3_b", "model_family": "minimax_h3", "required_vram_gb": 5.5, "render_origin": "local_rtx5060_q4k", "upscale_pipeline": "esrgan_4x"},
        ])
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["barrier_count"], 1)
        free_acts = [a for a in ok["actions"] if a["action"] == "http_post_free"]
        self.assertEqual(free_acts[0]["body"], {"unload_models": True, "free_memory": True})
        self.assertEqual(ok["exit_assertion"], {"listen_port_closed": True, "max_idle_vram_mib": 1500})

        bad = plan_comfyui_multi_model_session(
            [
                {"stage_id": "a", "model_family": "flux", "shared_gpu_mem_used_mb": 256.0, "render_origin": "local_rtx5060_q4k", "upscale_pipeline": "esrgan_4x"},
                {"stage_id": "b", "model_family": "wan22", "render_origin": "colab_l4", "upscale_pipeline": "bicubic"},
            ],
            comfyui_args=("--highvram",),
            is_windows=True,
        )
        self.assertFalse(bad["passed"])
        for code in (
            "forbidden_vram_mode_flag",
            "windows_shared_gpu_memory_spill",
            "mixed_render_origin_in_session",
            "mixed_upscale_pipeline_in_session",
        ):
            self.assertIn(code, bad["defects"])


class TestV061ContinuityLedgerAndQA(unittest.TestCase):
    def test_validate_ledger_schemas_and_defects(self) -> None:
        canonical = {
            "floorplan": {"living_room": {"practical_light_side": "screen-left"}},
            "screen_axis": {"chase_dir": "RIGHT -> LEFT"},
            "prop_ledger": {"cup": {"allowed_scenes": ["living_room"], "forbidden_scenes": ["kitchen"]}},
            "banned_base_refs": ["bad_base.png", "assets/old/poison.png"],
            "planned_durations_s": [5.33, 0.92, 2.92, 3.42],
        }
        self.assertTrue(validate_continuity_ledger(canonical)["passed"])

        v2_like = {
            "floorplan": {"living_room": {"sunlight": "screen-left"}, "kitchen": {"sunlight": "screen-left"}},
            "screen_axis": {"chase_direction": "RIGHT -> LEFT"},
            "prop_ledger": {"teacup": {"allowed_shots": ["S01"], "forbidden_shots": ["S02", "S03"]}},
            "continuity_refs": {"clean": "assets/refs/clean.png", "banned_refs": ["old_bad.png"]},
        }
        self.assertTrue(validate_continuity_ledger(v2_like)["passed"])

        bad_ledger = {
            "floorplan": {"living_room": {"practical_light_side": "north"}, "empty": {}},
            "prop_ledger": {"cup": {"allowed_scenes": ["kitchen"], "forbidden_scenes": ["kitchen"]}},
            "banned_base_refs": ["bad_base.png", "assets/old/poison.png"],
            "planned_durations_s": [2.0, 2.0, 2.0, 2.0],
        }
        rep = validate_continuity_ledger(
            bad_ledger,
            shot_ref_bindings={"S01": [r"assets\sub\..\bad_base.png"]},
        )
        self.assertFalse(rep["passed"])
        for code in (
            "invalid_practical_light_side",
            "floorplan_empty_room",
            "missing_screen_axis",
            "prop_scene_contradiction",
            "contaminated_base_ref_used",
            "planned_rhythm_low_cv",
        ):
            self.assertIn(code, rep["defects"])

        # Path-variant match on full relative banned path (including leading double-slash dot prefix).
        for variant in (r"proj\assets\tmp\..\old\poison.png", "//./assets/old/poison.png"):
            rep_path = validate_continuity_ledger(canonical, shot_ref_bindings={"S02": [variant]})
            self.assertIn("contaminated_base_ref_used", rep_path["defects"])
        # Case-insensitive prop_scene_contradiction and nested continuity_refs traversal.
        rep_ci = validate_continuity_ledger({
            "floorplan": {"living_room": {"practical_light_side": "screen-left"}},
            "screen_axis": {"dir": "RIGHT -> LEFT"},
            "prop_ledger": {
                "a": {"allowed_scenes": ["Kitchen"], "forbidden_scenes": ["kitchen"]},
                "b": {"allowed_shots": ["S01"], "forbidden_shots": ["s01"]},
            },
            "continuity_refs": {"extra_list": ["bad.png"], "banned_refs": ["bad.png"]},
        })
        self.assertFalse(rep_ci["passed"])
        self.assertIn("prop_scene_contradiction", rep_ci["defects"])
        self.assertIn("contaminated_base_ref_used", rep_ci["defects"])

    def test_open_koma_qa_ledger_cli(self) -> None:
        good = {
            "floorplan": {"living_room": {"practical_light_side": "screen-left"}},
            "screen_axis": {"dir": "RIGHT -> LEFT"},
            "prop_ledger": {"cup": {"allowed_shots": ["S01"], "forbidden_shots": ["S02"]}},
            "banned_base_refs": ["bad.png"],
            "planned_durations_s": [5.2, 0.9, 2.8, 3.6],
        }
        bad = {
            "floorplan": {},
            "prop_ledger": {"cup": {"allowed_shots": ["S01"], "forbidden_shots": ["S01"]}},
        }
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.json"
            p_bad = Path(td) / "bad.json"
            p_ok.write_text(json.dumps(good, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            p_bad.write_text(json.dumps(bad, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            with contextlib.redirect_stdout(io.StringIO()):
                rc_ok = qa_main(["--ledger", str(p_ok), "--json"])
                rc_bad = qa_main(["--ledger", str(p_bad), "--json"])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(rc_bad, 1)


if __name__ == "__main__":
    unittest.main()
