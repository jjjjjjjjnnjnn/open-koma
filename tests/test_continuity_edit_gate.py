# SPDX-License-Identifier: Apache-2.0
"""Regression and edge-case tests for v3 cross-shot continuity & anti-jump-cut gates."""
from __future__ import annotations

import json
import math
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

from koma_h3.v3 import (
    audit_cross_shot_boundary_metrics,
    audit_cut_audio_continuity,
    audit_edit_timeline_continuity,
    evaluate_whole_film_release,
)
from koma_h3.v3.qa import (
    audit_cross_shot_boundary_metrics as qa_boundary,
    audit_cut_audio_continuity as qa_audio,
    audit_edit_timeline_continuity as qa_timeline,
)


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON token: {tok}")


def _run_py(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-X", "utf8", "-B", *args],
        cwd=str(REPO_ROOT),
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _textured_plate(np: object, *, h: int = 64, w: int = 96, base: tuple[float, float, float] = (90.0, 95.0, 100.0), amp: float = 28.0) -> object:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)  # type: ignore[attr-defined]
    pat = np.sin(xx * 0.65) * np.cos(yy * 0.55) + 0.5 * np.sin((xx + yy) * 0.9)  # type: ignore[attr-defined]
    img = np.stack([  # type: ignore[attr-defined]
        base[0] + amp * pat,
        base[1] + amp * pat,
        base[2] + amp * pat,
    ], axis=-1)
    return np.clip(img, 0.0, 255.0).astype(np.uint8)  # type: ignore[attr-defined]


class TestContinuityEditGate(unittest.TestCase):
    def test_exports_and_zero_heavy_imports_in_clean_subprocess(self) -> None:
        self.assertIs(audit_edit_timeline_continuity, qa_timeline)
        self.assertIs(audit_cross_shot_boundary_metrics, qa_boundary)
        self.assertIs(audit_cut_audio_continuity, qa_audio)
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.v3.qa.continuity_edit_gate; "
            "import koma_h3.v3.qa; "
            "import koma_h3.v3; "
            "banned = ('numpy', 'torch', 'cv2', 'PIL', 'scipy', 'diffusers', 'transformers'); "
            "leaked = [m for m in banned if m in sys.modules]; "
            "assert not leaked, f'leaked={leaked}'; "
            "print('CLEAN_CONTINUITY_EDIT_GATE_IMPORTS')"
        )
        proc = _run_py("-c", probe)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("CLEAN_CONTINUITY_EDIT_GATE_IMPORTS", proc.stdout)

    def test_timeline_clean_pass_and_mapping_shapes(self) -> None:
        clean_shots = [
            {"id": "S01", "kind": "story_shot", "origin": "local_q4k", "source_path": "clips/s01.mp4", "source_segments_excl": [[0, 36]], "duration_s": 1.5},
            {"id": "S02", "kind": "story_shot", "origin": "local_q4k", "source_path": "clips/s02.mp4", "source_segments_excl": [[0, 120]], "duration_s": 5.0},
            {"id": "B01", "kind": "non_diffusion_bridge", "duration_s": 0.9},
            {"id": "S03", "kind": "story_shot", "origin": "local_q4k", "source_path": "clips/s03.mp4", "source_segments_excl": [[0, 48]], "duration_s": 2.0},
            {"id": "S04", "kind": "story_shot", "origin": "local_q4k", "source_path": "clips/s04.mp4", "source_segments_excl": [[0, 108]], "duration_s": 4.5},
        ]
        for inp in (clean_shots, {"timeline": clean_shots}, {"shots": clean_shots}):
            rep = audit_edit_timeline_continuity(inp)
            self.assertTrue(rep["passed"], rep)
            self.assertEqual(rep["defects"], [])
            self.assertEqual(rep["story_shot_count"], 4)
            self.assertEqual(rep["bridge_count"], 1)
            self.assertEqual(rep["origins"], ["local_q4k"])
            self.assertEqual(rep["jump_cut_shots"], [])
            self.assertGreaterEqual(rep["duration_cv"], 0.35)
            self.assertLessEqual(rep["bridge_ratio"], 0.10)

        # Contiguous same-source split (no frame gap/rewind) must PASS.
        contig = [
            {"id": "S01a", "backend_id": "wan22_ti2v_5b", "source_path": "clips/take1.mp4", "source_segments_excl": [[0, 24]], "duration_s": 1.0},
            {"id": "S01b", "backend_id": "wan22_ti2v_5b", "source_path": "clips/take1.mp4", "source_segments_excl": [[24, 48]], "duration_s": 1.0},
        ]
        self.assertTrue(audit_edit_timeline_continuity(contig)["passed"])

    def test_timeline_reproduces_chibi_thor_all_4_defects(self) -> None:
        # Mirrors the exact defects from the historical chibi_static_thor_real_1080p.mp4 cut.
        bad = {
            "timeline": [
                {"id": "S01_v2", "kind": "story_shot", "origin": "local_rtx5060_q4k", "source_path": "shots/s01.mp4", "source_segments_excl": [[0, 71]], "first_src_frame": 0, "last_src_frame": 70, "duration_s": 2.9583},
                {"id": "S02", "kind": "story_shot", "origin": "route_b_l4_w6a8", "source_path": "shots/s02.mp4", "source_segments_excl": [[10, 20], [44, 82]], "first_src_frame": 10, "last_src_frame": 81, "duration_s": 2.0},
                {"id": "S03", "kind": "story_shot", "origin": "route_b_l4_w6a8", "source_path": "shots/s03.mp4", "source_segments_excl": [[16, 81]], "first_src_frame": 16, "last_src_frame": 80, "duration_s": 2.7083},
                {"id": "S04_v2", "kind": "story_shot", "origin": "local_rtx5060_q4k", "source_path": "shots/s04.mp4", "source_segments_excl": [[0, 21], [43, 68]], "first_src_frame": 0, "last_src_frame": 67, "duration_s": 1.9167},
                {"id": "TransA", "kind": "non_diffusion_bridge", "duration_s": 0.50},
                {"id": "S05_v2", "kind": "story_shot", "origin": "local_rtx5060_q4k", "source_path": "shots/s05.mp4", "source_segments_excl": [[0, 71]], "first_src_frame": 0, "last_src_frame": 70, "duration_s": 2.9583},
                {"id": "TransB", "kind": "non_diffusion_bridge", "duration_s": 0.42},
                {"id": "S06", "kind": "story_shot", "origin": "route_b_l4_w6a8", "source_path": "shots/s06.mp4", "source_segments_excl": [[0, 78]], "first_src_frame": 0, "last_src_frame": 77, "duration_s": 3.25},
            ]
        }
        rep = audit_edit_timeline_continuity(bad)
        self.assertFalse(rep["passed"])
        self.assertAlmostEqual(rep["duration_cv"], 0.191, delta=0.005)
        self.assertEqual(rep["bridge_count"], 2)
        self.assertEqual(rep["jump_cut_shots"], ["S02", "S04_v2"])
        self.assertEqual(set(rep["origins"]), {"local_rtx5060_q4k", "route_b_l4_w6a8"})
        for code in (
            "same_camera_internal_jump_cut",
            "uniform_shot_rhythm_low_cv",
            "excessive_black_bridge_crutch",
            "mixed_render_origin_mismatch",
        ):
            self.assertIn(code, rep["defects"], rep)

        # Same-source consecutive shot gap (rewind/excision) and bridge ratio > 0.10.
        gap_tl = [
            {"id": "A", "backend_id": "wan22_ti2v_5b", "source_path": "shots/same.mp4", "first_src_frame": 0, "last_src_frame": 20, "duration_s": 2.0},
            {"id": "B", "kind": "non_diffusion_bridge", "duration_s": 0.8},
            {"id": "C", "backend_id": "wan22_ti2v_5b", "source_path": "shots/same.mp4", "first_src_frame": 30, "last_src_frame": 50, "duration_s": 2.0},
        ]
        gap_rep = audit_edit_timeline_continuity(gap_tl, require_single_origin=True)
        self.assertFalse(gap_rep["passed"])
        self.assertIn("same_camera_internal_jump_cut", gap_rep["defects"])
        self.assertIn("excessive_black_bridge_crutch", gap_rep["defects"])
        self.assertEqual(gap_rep["jump_cut_shots"], ["C"])

        # Bridge count <= 1, ratio <= 0.10, single origin False allows mixed origins.
        mixed_ok = [
            {"id": "S1", "origin": "o1", "duration_s": 2.0},
            {"id": "S2", "origin": "o2", "duration_s": 2.0},
        ]
        self.assertTrue(audit_edit_timeline_continuity(mixed_ok, require_single_origin=False)["passed"])

        # Case / redundant slash source_path normalization still catches same-source frame gaps.
        norm_gap = [
            {"id": "A", "origin": "local", "source_path": r"Shots\\.\Take1.MP4", "source_segments_excl": [[0, 24]], "duration_s": 2.0},
            {"id": "B", "origin": "local", "source_path": "shots/take1.mp4", "source_segments_excl": [[30, 54]], "duration_s": 2.0},
        ]
        norm_rep = audit_edit_timeline_continuity(norm_gap)
        self.assertFalse(norm_rep["passed"])
        self.assertIn("same_camera_internal_jump_cut", norm_rep["defects"])
        self.assertEqual(norm_rep["jump_cut_shots"], ["B"])

        # Blank origin="" alongside non-empty origin="local" fails deterministically even if backend_id matches.
        blank_orig = [
            {"id": "S1", "origin": "local", "backend_id": "wan22_ti2v_5b", "duration_s": 2.0},
            {"id": "S2", "origin": "", "backend_id": "wan22_ti2v_5b", "duration_s": 2.0},
        ]
        bo_rep = audit_edit_timeline_continuity(blank_orig)
        self.assertFalse(bo_rep["passed"])
        self.assertIn("mixed_render_origin_mismatch", bo_rep["defects"])
        self.assertEqual(bo_rep["origins"], ["local", "<missing>"])

    def test_timeline_strict_validation_errors(self) -> None:
        bad_cases = [
            [],
            {"other": []},
            [{"id": "B", "kind": "non_diffusion_bridge", "duration_s": 0.5}],
            [{"id": "S", "duration_s": 0.0}],
            [{"id": "S", "duration_s": -1.0}],
            [{"id": "S", "duration_s": True}],
            [{"id": "S", "duration_s": float("nan")}],
            [{"id": "S", "duration_s": float("inf")}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": []}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": [[10, 10]]}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": [[20, 10]]}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": [[True, 5]]}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": [[1.5, 5]]}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": [[0, 5, 6]]}],
            [{"id": "S", "duration_s": 1.0, "kind": "story_shott"}],
            [{"id": "S", "duration_s": 1.0, "first_src_frame": 20, "last_src_frame": 10}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": [[0, 10]], "first_src_frame": 1, "last_src_frame": 9}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": [[0, 10]], "first_src_frame": 0, "last_src_frame": 10}],
            [{"id": "S", "duration_s": 1.0, "source_segments_excl": [[0, 10]], "last_src_frame": 5}],
        ]
        for case in bad_cases:
            with self.assertRaises(ValueError, msg=f"case={case!r}"):
                audit_edit_timeline_continuity(case)
        with self.assertRaises(ValueError):
            audit_edit_timeline_continuity([{"id": "S", "duration_s": 1.0}], max_black_bridges=True)  # type: ignore[arg-type]

    def test_boundary_metrics_clean_pass_float_and_flat_frames(self) -> None:
        import numpy as np

        plate_a = _textured_plate(np, base=(100.0, 105.0, 110.0), amp=24.0)
        plate_b = _textured_plate(np, base=(105.0, 109.0, 113.0), amp=24.0)
        clip_a = np.repeat(plate_a[None, ...], 5, axis=0)
        clip_b = np.repeat(plate_b[None, ...], 5, axis=0)
        # Dict input (uint8) and tuple-sequence input (normalized float 0..1).
        rep_u8 = audit_cross_shot_boundary_metrics({"S01": clip_a, "S02": clip_b})
        self.assertTrue(rep_u8["passed"], rep_u8)
        self.assertEqual(rep_u8["defects"], [])
        rep_f = audit_cross_shot_boundary_metrics([("S01", clip_a / 255.0), ("S02", clip_b / 255.0)])
        self.assertTrue(rep_f["passed"], rep_f)
        self.assertAlmostEqual(rep_u8["boundaries"][0]["luma_delta"], rep_f["boundaries"][0]["luma_delta"], delta=0.05)

        # Flat frames must not divide by zero (lap_var guarded with max(..., 1.0)).
        flat = np.full((4, 32, 32, 3), 120, dtype=np.uint8)
        rep_flat = audit_cross_shot_boundary_metrics({"F1": flat, "F2": flat})
        self.assertTrue(rep_flat["passed"], rep_flat)
        self.assertEqual(rep_flat["boundaries"][0]["lap_var_ratio"], 1.0)

    def test_boundary_metrics_reproduces_chibi_thor_and_motivated_cuts(self) -> None:
        import numpy as np

        # Shot A: base luma ~95, tint ~+5 (B-R), textured amp=30.
        base_a = _textured_plate(np, h=64, w=96, base=(92.0, 95.0, 97.0), amp=30.0)
        clip_a = np.repeat(base_a[None, ...], 6, axis=0)
        # Inject locked-camera jump cut at frame index 3: small patch flips luminance keeping hist_sim >= 0.992.
        # Keep the background identical and swap left/right halves of a textured region (same histogram, high MAD!).
        clip_a[3:] = np.flip(clip_a[3:], axis=2)

        # Shot B: luma +22.7, tint +10.6 (B-R shifted from +5 to +15.6), lap_var ~2.3x higher (amp scaled sqrt(2.3)).
        # Δluma = 0.2126*dR + 0.7152*dG + 0.0722*dB = +22.7, dB - dR = +10.6.
        # Pick dR = 19.0, dB = 29.6, dG = (22.7 - 0.2126*19.0 - 0.0722*29.6) / 0.7152 ≈ 23.10.
        base_b = _textured_plate(np, h=64, w=96, base=(92.0 + 19.0, 95.0 + 23.1, 97.0 + 29.6), amp=30.0 * math.sqrt(2.3))
        clip_b = np.repeat(base_b[None, ...], 6, axis=0)

        rep = audit_cross_shot_boundary_metrics({"S01": clip_a, "S02": clip_b})
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["per_shot"]["S01"]["interior_jump_frames"], [3])
        for code in (
            "interior_locked_camera_jump_cut",
            "cross_shot_luma_jump",
            "cross_shot_color_tint_shift",
            "cross_shot_sharpness_step",
        ):
            self.assertIn(code, rep["defects"], rep)
        b0 = rep["boundaries"][0]
        self.assertAlmostEqual(b0["luma_delta"], 22.7, delta=1.5)
        self.assertAlmostEqual(b0["tint_delta"], 10.6, delta=1.5)
        self.assertGreater(b0["lap_var_ratio"], 2.0)

        # Distinct color histogram triggers cross_shot_hist_discontinuity (< 0.65).
        clip_c = np.repeat(_textured_plate(np, h=64, w=96, base=(210.0, 40.0, 30.0), amp=8.0)[None, ...], 4, axis=0)
        rep_hist = audit_cross_shot_boundary_metrics({"S01": np.repeat(base_a[None, ...], 4, axis=0), "S03": clip_c})
        self.assertFalse(rep_hist["passed"])
        self.assertIn("cross_shot_hist_discontinuity", rep_hist["defects"], rep_hist)
        self.assertLess(rep_hist["boundaries"][0]["hist_sim"], 0.65)

        # Motivated scene cut skips luma/tint/hist checks, BUT cross_shot_sharpness_step ALWAYS runs!
        clip_clean_a = np.repeat(base_a[None, ...], 4, axis=0)
        rep_mot = audit_cross_shot_boundary_metrics({"S01": clip_clean_a, "S02": clip_b}, motivated_scene_cuts=("S02",))
        self.assertFalse(rep_mot["passed"])
        self.assertEqual(rep_mot["defects"], ["cross_shot_sharpness_step"])
        self.assertTrue(rep_mot["boundaries"][0]["motivated"])

        # Float [0..1] overshoot (1.0001) must still scale by 255 and catch all boundary defects.
        fa = clip_clean_a.astype(np.float32) / np.float32(255.0)
        fb = clip_b.astype(np.float32) / np.float32(255.0)
        fa[0, 0, 0, 0] = np.float32(1.0001)
        rep_ovs = audit_cross_shot_boundary_metrics({"S01": fa, "S02": fb})
        self.assertFalse(rep_ovs["passed"], rep_ovs)
        for code in ("cross_shot_luma_jump", "cross_shot_color_tint_shift", "cross_shot_sharpness_step"):
            self.assertIn(code, rep_ovs["defects"], rep_ovs)

        # Bad inputs rejected.
        with self.assertRaises(ValueError):
            audit_cross_shot_boundary_metrics({})
        with self.assertRaises(ValueError):
            audit_cross_shot_boundary_metrics({"S01": np.zeros((1, 8, 8, 3), dtype=np.uint8)})
        with self.assertRaises(ValueError):
            audit_cross_shot_boundary_metrics({"S01": np.zeros((2, 8, 8, 3), dtype=bool)})
        bad_nan = np.zeros((2, 8, 8, 3), dtype=np.float32)
        bad_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            audit_cross_shot_boundary_metrics({"S01": bad_nan})

    def test_audio_continuity_pass_cliffs_silence_ma_and_shapes(self) -> None:
        import numpy as np

        sr = 8000
        t = np.arange(sr * 4, dtype=np.float64) / float(sr)
        # Steady -18 dBFS bed (amp ~0.18) -> zero dry silence, zero cut cliffs.
        steady = 0.18 * np.sin(2.0 * math.pi * 220.0 * t)
        rep_ok = audit_cut_audio_continuity(steady, sr, [1.0, 2.0, 3.0])
        self.assertTrue(rep_ok["passed"], rep_ok)
        self.assertEqual(rep_ok["silence_lt36db_ratio"], 0.0)
        self.assertEqual(rep_ok["cliff_fraction"], 0.0)

        # Stereo [N, 2], [2, N], [N, 1], [1, N], and int16 scaling.
        for arr in (
            np.stack([steady, steady], axis=1),
            np.stack([steady, steady], axis=0),
            steady[:, None],
            steady[None, :],
            np.rint(steady * 32767.0).astype(np.int16),
        ):
            r = audit_cut_audio_continuity(arr, sr, [1.0, 2.0])
            self.assertTrue(r["passed"], f"shape={arr.shape} dtype={arr.dtype}: {r}")

        # Reproduce ~50.3% dry silence + ±20 dB cut cliffs at t=1.0, 2.0, 3.0.
        pcm = np.zeros(sr * 4, dtype=np.float64)
        # Active segments: [0.0, 1.0) at -12 dBFS and [2.0, 2.988) at -12 dBFS; silence elsewhere (~50.3%).
        pcm[0:sr] = 0.35 * np.sin(2.0 * math.pi * 220.0 * t[0:sr])
        pcm[2 * sr : int(2.988 * sr)] = 0.35 * np.sin(2.0 * math.pi * 220.0 * t[2 * sr : int(2.988 * sr)])
        # Add -34 dBFS quiet hiss in silence windows so jump is ~22 dB (wait: keeps < -36 dB? Use 0.008 ≈ -45 dBFS).
        quiet_mask = pcm == 0.0
        pcm[quiet_mask] = 0.008 * np.sin(2.0 * math.pi * 110.0 * t[quiet_mask])
        rep_bad = audit_cut_audio_continuity(pcm, sr, [1.0, 2.0, 3.0])
        self.assertFalse(rep_bad["passed"])
        self.assertIn("excessive_dry_silence_no_glue", rep_bad["defects"])
        self.assertIn("audio_cut_cliff_discontinuity", rep_bad["defects"])
        self.assertAlmostEqual(rep_bad["silence_lt36db_ratio"], 0.503, delta=0.03)
        self.assertEqual(rep_bad["cliff_fraction"], 1.0)
        for chk in rep_bad["cut_checks"]:
            self.assertGreater(chk["jump_db"], 20.0)

        # allow_intentional_ma_cuts skips specified cut indices (no cliff failure when all cliffs are intentional).
        rep_ma = audit_cut_audio_continuity(pcm, sr, [1.0, 2.0, 3.0], max_silence_lt36db_ratio=0.90, allow_intentional_ma_cuts=(0, 1, 2))
        self.assertTrue(rep_ma["passed"], rep_ma)
        self.assertEqual(rep_ma["cliff_fraction"], 0.0)

        # Unsigned PCM midpoint centering: uint8=128 and uint16=32768 must read as 100% digital silence.
        for u_arr in (np.full(sr, 128, dtype=np.uint8), np.full(sr, 32768, dtype=np.uint16)):
            u_rep = audit_cut_audio_continuity(u_arr, sr, [0.5])
            self.assertFalse(u_rep["passed"], f"dtype={u_arr.dtype}: {u_rep}")
            self.assertEqual(u_rep["silence_lt36db_ratio"], 1.0)
            self.assertIn("excessive_dry_silence_no_glue", u_rep["defects"])

        # Validation errors (including out-of-range cut_times_s and float overflow).
        for bad_pcm in (np.array([], dtype=np.float32), np.array([True, False]), np.array([float("nan"), 0.0]), np.zeros((16, 3), dtype=np.float32)):
            with self.assertRaises(ValueError):
                audit_cut_audio_continuity(bad_pcm, sr, [0.1])
        for bad_cut in (999.0, 1e308, -0.1):
            with self.assertRaises(ValueError, msg=f"bad_cut={bad_cut!r}"):
                audit_cut_audio_continuity(steady, sr, [bad_cut])
        with self.assertRaises(ValueError):
            audit_cut_audio_continuity(steady, True, [1.0])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_cut_audio_continuity(steady, sr, [1.0], allow_intentional_ma_cuts=[True])  # type: ignore[list-item]

    def test_release_audit_and_open_koma_qa_cli(self) -> None:
        ok_base = {"shot_acting_reports": {"S01": {"passed": True}}, "sharpness_report": {"passed": True}, "audio_report": {"passed": True}}
        self.assertTrue(evaluate_whole_film_release(**ok_base, edit_continuity_report={"passed": True})["overall_pass"])
        for bad_rep in ({"passed": False}, {"passed": "yes"}, "invalid"):
            res = evaluate_whole_film_release(**ok_base, edit_continuity_report=bad_rep)  # type: ignore[arg-type]
            self.assertFalse(res["overall_pass"])
            self.assertIn("edit_continuity_gate", res["failed_gates"])

        qa_script = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        no_args = _run_py(qa_script, "--json")
        self.assertEqual(no_args.returncode, 1)
        self.assertIn("--edit-continuity", json.loads(no_args.stdout)["error"])

        with tempfile.TemporaryDirectory(prefix="koma_edit_") as td:
            td_p = Path(td)
            ok_p = td_p / "edit_ok.json"
            ok_p.write_bytes((json.dumps({"timeline": [
                {"id": "S01", "origin": "local_q4k", "source_segments_excl": [[0, 36]], "duration_s": 1.5},
                {"id": "S02", "origin": "local_q4k", "source_segments_excl": [[0, 120]], "duration_s": 5.0},
                {"id": "S03", "origin": "local_q4k", "source_segments_excl": [[0, 48]], "duration_s": 2.0},
                {"id": "S04", "origin": "local_q4k", "source_segments_excl": [[0, 108]], "duration_s": 4.5},
            ]}, allow_nan=False) + "\n").encode("utf-8"))
            pr_ok = _run_py(qa_script, "--edit-continuity", str(ok_p), "--json")
            self.assertEqual(pr_ok.returncode, 0, pr_ok.stderr or pr_ok.stdout)
            d_ok = json.loads(pr_ok.stdout, parse_constant=_reject_nonfinite)
            self.assertTrue(d_ok["passed"])
            self.assertEqual(d_ok["checks"][0]["kind"], "edit_continuity")

            bad_p = td_p / "edit_bad.json"
            bad_p.write_bytes((json.dumps({"timeline": [
                {"id": "S01", "origin": "a", "source_segments_excl": [[0, 10], [20, 30]], "duration_s": 2.0},
                {"id": "S02", "origin": "b", "duration_s": 2.0},
                {"id": "B1", "kind": "non_diffusion_bridge", "duration_s": 0.4},
                {"id": "S03", "origin": "a", "duration_s": 2.0},
                {"id": "B2", "kind": "non_diffusion_bridge", "duration_s": 0.4},
                {"id": "S04", "origin": "b", "duration_s": 2.0},
            ]}, allow_nan=False) + "\n").encode("utf-8"))
            pr_bad = _run_py(qa_script, "--edit-continuity", str(bad_p), "--json")
            self.assertEqual(pr_bad.returncode, 1)
            errs = json.loads(pr_bad.stdout, parse_constant=_reject_nonfinite)["checks"][0]["errors"]
            for code in (
                "edit_continuity:same_camera_internal_jump_cut",
                "edit_continuity:uniform_shot_rhythm_low_cv",
                "edit_continuity:excessive_black_bridge_crutch",
                "edit_continuity:mixed_render_origin_mismatch",
            ):
                self.assertIn(code, errs)

            pii_p = td_p / "edit_pii.json"
            home_tok = "/" + "home" + "/alice/clip.mp4"
            pii_p.write_bytes((json.dumps({"timeline": [{"id": "S01", "source_path": home_tok, "duration_s": 2.0}]}, allow_nan=False) + "\n").encode("utf-8"))
            pr_pii = _run_py(qa_script, "--edit-continuity", str(pii_p), "--json")
            self.assertEqual(pr_pii.returncode, 1)
            self.assertIn("pii_home_path_leak", json.loads(pr_pii.stdout)["checks"][0]["errors"])

            nan_p = td_p / "edit_nan.json"
            nan_p.write_bytes(b'{"timeline":[{"id":"S01","duration_s":NaN}]}\n')
            pr_nan = _run_py(qa_script, "--edit-continuity", str(nan_p), "--json")
            self.assertEqual(pr_nan.returncode, 1)
            self.assertTrue(any(e.startswith("invalid_json:") for e in json.loads(pr_nan.stdout)["checks"][0]["errors"]))

            crlf_p = td_p / "edit_crlf.json"
            crlf_p.write_bytes(b'{"timeline":[{"id":"S01","duration_s":2.0}]}\r\n')
            pr_crlf = _run_py(qa_script, "--edit-continuity", str(crlf_p), "--json")
            self.assertEqual(pr_crlf.returncode, 1)
            self.assertIn("crlf_forbidden", json.loads(pr_crlf.stdout)["checks"][0]["errors"])

            arr_p = td_p / "edit_array.json"
            arr_p.write_bytes((json.dumps([
                {"id": "S01", "origin": "local_q4k", "duration_s": 1.5},
                {"id": "S02", "origin": "local_q4k", "duration_s": 5.0},
                {"id": "S03", "origin": "local_q4k", "duration_s": 2.0},
                {"id": "S04", "origin": "local_q4k", "duration_s": 4.5},
            ], allow_nan=False) + "\n").encode("utf-8"))
            pr_arr = _run_py(qa_script, "--edit-continuity", str(arr_p), "--json")
            self.assertEqual(pr_arr.returncode, 0, pr_arr.stderr or pr_arr.stdout)
            self.assertTrue(json.loads(pr_arr.stdout, parse_constant=_reject_nonfinite)["passed"])

            scalar_p = td_p / "edit_scalar.json"
            scalar_p.write_bytes(b"42\n")
            pr_sc = _run_py(qa_script, "--edit-continuity", str(scalar_p), "--json")
            self.assertEqual(pr_sc.returncode, 1)
            self.assertIn("edit_continuity_root_must_be_object_or_array", json.loads(pr_sc.stdout)["checks"][0]["errors"])

    def test_on_twos_holds_and_multiframe_flash_no_false_jump_cut(self) -> None:
        import numpy as np

        base = _textured_plate(np, h=64, w=96, base=(96.0, 100.0, 104.0), amp=32.0)
        # Authentic on-2s cel sequence with brief lead-in hold: >50% 0-diff frames so raw median_mad == 0.0.
        frames = [base.copy() for _ in range(6)] + [np.roll(base, shift=(idx // 2) * 2, axis=1) for idx in range(18)]
        # Insert a 3-frame impact flash burst (adjacent high-MAD frames keeping identical histogram via spatial mirror/roll).
        frames[16] = np.flip(frames[15], axis=1)
        frames[17] = np.roll(frames[16], shift=12, axis=1)
        frames[18] = np.flip(frames[17], axis=1)
        clip = np.stack(frames, axis=0)
        rep = audit_cross_shot_boundary_metrics({"S01_on2s": clip})
        self.assertEqual(rep["per_shot"]["S01_on2s"]["median_mad"], 0.0)
        self.assertGreater(rep["per_shot"]["S01_on2s"]["max_mad"], 12.0)
        self.assertTrue(rep["passed"], rep)
        self.assertEqual(rep["per_shot"]["S01_on2s"]["interior_jump_frames"], [])

    def test_isolated_jump_cut_in_active_shot_still_fails(self) -> None:
        import numpy as np

        base = _textured_plate(np, h=64, w=96, base=(96.0, 100.0, 104.0), amp=32.0).astype(np.int16)
        # Continuous mild motion (MAD == 2.0/255) with one isolated high-MAD horizontal flip+roll at frame 6.
        frames = []
        for idx in range(12):
            cur = np.clip(base + (2 if idx % 2 else 0), 0, 255).astype(np.uint8)
            frames.append(cur if idx < 6 else np.roll(np.flip(cur, axis=1), shift=7, axis=1))
        clip = np.stack(frames, axis=0)
        rep = audit_cross_shot_boundary_metrics({"S01_active": clip})
        self.assertAlmostEqual(rep["per_shot"]["S01_active"]["median_mad"], 2.0, delta=0.1)
        self.assertGreater(rep["per_shot"]["S01_active"]["max_mad"], 12.0)
        self.assertFalse(rep["passed"], rep)
        self.assertIn("interior_locked_camera_jump_cut", rep["defects"])
        self.assertEqual(rep["per_shot"]["S01_active"]["interior_jump_frames"], [6])

        # PoC B1: 2 consecutive jump cuts (not a 3+-frame burst) MUST still fail.
        b1_frames = []
        for idx in range(12):
            cur = np.clip(base + (2 if idx % 2 else 0), 0, 255).astype(np.uint8)
            if idx == 6:
                b1_frames.append(np.roll(cur, shift=12, axis=1))
            elif idx >= 7:
                b1_frames.append(np.roll(np.flip(cur, axis=1), shift=27, axis=1))
            else:
                b1_frames.append(cur)
        rep_b1 = audit_cross_shot_boundary_metrics({"S01_b1": np.stack(b1_frames, axis=0)})
        self.assertFalse(rep_b1["passed"], rep_b1)
        self.assertIn("interior_locked_camera_jump_cut", rep_b1["defects"])
        self.assertEqual(rep_b1["per_shot"]["S01_b1"]["interior_jump_frames"], [6, 7])

        # PoC B3: 1-frame A->B->A corrupt glitch (2 adjacent high-MAD edges) MUST still fail.
        b3_frames = [np.clip(base + (2 if idx % 2 else 0), 0, 255).astype(np.uint8) for idx in range(12)]
        b3_frames[6] = np.roll(np.flip(b3_frames[6], axis=1), shift=7, axis=1)
        rep_b3 = audit_cross_shot_boundary_metrics({"S01_b3": np.stack(b3_frames, axis=0)})
        self.assertFalse(rep_b3["passed"], rep_b3)
        self.assertIn("interior_locked_camera_jump_cut", rep_b3["defects"])
        self.assertEqual(rep_b3["per_shot"]["S01_b3"]["interior_jump_frames"], [6, 7])

    def test_motivated_insert_cuts_and_validation(self) -> None:
        import numpy as np

        wide_a = _textured_plate(np, h=64, w=96, base=(92.0, 95.0, 97.0), amp=55.0)
        # Macro cutaway: big luma (+22.7) and tint (+10.6) shift, matching sharpness (amp=55.0) and hist_sim >= 0.65.
        wide_b = _textured_plate(np, h=64, w=96, base=(111.0, 118.1, 126.6), amp=55.0)
        clip_a = np.repeat(wide_a[None, ...], 4, axis=0)
        clip_b = np.repeat(wide_b[None, ...], 4, axis=0)
        rep_ins = audit_cross_shot_boundary_metrics({"S01": clip_a, "S02": clip_b}, motivated_insert_cuts=("S02",))
        self.assertGreater(abs(rep_ins["boundaries"][0]["luma_delta"]), 18.0)
        self.assertGreater(abs(rep_ins["boundaries"][0]["tint_delta"]), 10.0)
        self.assertGreaterEqual(rep_ins["boundaries"][0]["hist_sim"], 0.65)
        self.assertTrue(rep_ins["passed"], rep_ins)

        # Sharpness step (2.3x) MUST still fail even when S02 is in motivated_insert_cuts.
        wide_sharp = _textured_plate(np, h=64, w=96, base=(111.0, 118.1, 126.6), amp=55.0 * math.sqrt(2.3))
        rep_sharp = audit_cross_shot_boundary_metrics(
            {"S01": clip_a, "S02": np.repeat(wide_sharp[None, ...], 4, axis=0)},
            motivated_insert_cuts=("S02",),
        )
        self.assertFalse(rep_sharp["passed"], rep_sharp)
        self.assertIn("cross_shot_sharpness_step", rep_sharp["defects"])
        self.assertNotIn("cross_shot_luma_jump", rep_sharp["defects"])
        self.assertNotIn("cross_shot_color_tint_shift", rep_sharp["defects"])

        # Low hist_sim MUST still fail even when S02 is in motivated_insert_cuts (also covers sid_a in ins_cuts).
        clip_hist_bad = np.repeat(_textured_plate(np, h=64, w=96, base=(210.0, 40.0, 30.0), amp=8.0)[None, ...], 4, axis=0)
        rep_hist = audit_cross_shot_boundary_metrics({"S02": clip_a, "S03": clip_hist_bad}, motivated_insert_cuts=("S02",))
        self.assertFalse(rep_hist["passed"], rep_hist)
        self.assertIn("cross_shot_hist_discontinuity", rep_hist["defects"])
        self.assertNotIn("cross_shot_luma_jump", rep_hist["defects"])
        self.assertNotIn("cross_shot_color_tint_shift", rep_hist["defects"])

        # Invalid motivated_insert_cuts (string "S02" or non-str item [123]) must raise ValueError.
        with self.assertRaises(ValueError):
            audit_cross_shot_boundary_metrics({"S01": clip_a, "S02": clip_b}, motivated_insert_cuts="S02")
        with self.assertRaises(ValueError):
            audit_cross_shot_boundary_metrics({"S01": clip_a, "S02": clip_b}, motivated_insert_cuts=[123])  # type: ignore[list-item]

    def test_daily_comedy_cel_preset_apache_only_cli(self) -> None:
        qa_script = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        preset_path = str(REPO_ROOT / "presets" / "daily_comedy_cel_v1" / "preset.json")
        pr = _run_py(qa_script, "--preset", preset_path, "--apache-only", "--json")
        self.assertEqual(pr.returncode, 0, pr.stderr or pr.stdout)
        payload = json.loads(pr.stdout, parse_constant=_reject_nonfinite)
        self.assertTrue(payload["passed"], payload)
        self.assertEqual(payload["checks"][0]["kind"], "preset")


if __name__ == "__main__":
    unittest.main()
