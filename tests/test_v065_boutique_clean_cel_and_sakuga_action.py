# SPDX-License-Identifier: Apache-2.0
"""Phase 12 v0.6.5 tests: smooth C1 pastel fix, boutique selective-chroma cel, sakuga action continuity."""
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

from koma_h3.v3.design import (
    ActionCutSpec,
    SakugaSequenceSpec,
    apply_tv_sol_pastel_satsuei,
    audit_sakuga_action_plan,
    audit_sakuga_cut_momentum_pixels,
    trim_clip_head_tail_by_velocity,
)
from koma_h3.v3.qa import audit_production_bundle_preflight
from koma_h3.v3.satsuei import (
    BoutiqueCleanCelSpec,
    apply_boutique_selective_chroma_cel,
    apply_sakuga_hitstop_and_clash_accent,
    audit_boutique_clean_cel_quality,
    purify_cel_frame,
)


def _boutique_plate(h: int = 72, w: int = 96):
    import numpy as np
    img = np.full((h, w, 3), (124, 134, 148), dtype=np.uint8)
    img[6:20, 8:28] = (242, 244, 248)   # Clean highlight white
    img[18:56, 40:64] = (14, 16, 22)    # Dark shadow silhouette base
    img[22:50, 44:60] = (46, 178, 224)  # Vivid focal accent
    return img


def _kinetic_clip(n: int = 16, x_start: int = 18, step: int = 3, y0: int = 22, dead_head: int = 0, dead_tail: int = 0):
    import numpy as np
    seq = []
    for t in range(n):
        fr = np.full((64, 96, 3), (42, 48, 62), dtype=np.uint8)
        eff_t = max(0, min(n - 1 - dead_head - dead_tail, t - dead_head))
        x0 = max(2, min(72, x_start + eff_t * step))
        fr[y0 : y0 + 20, x0 : x0 + 18] = (210, 228, 248)
        seq.append(fr)
    return seq


class TestPhase12BoutiqueCleanCel(unittest.TestCase):
    def test_smoothstep_fixes_dark_brown_blotch_regression(self) -> None:
        import numpy as np
        # Smooth dark cool-blue gradient crossing val=0.36 must stay C1 smooth without rusty brown paint.
        grad = _boutique_plate()
        for y in range(28, 68):
            v = int(round(56 + (y - 28) * 1.15))
            grad[y, 6:36] = (int(v * 0.35), int(v * 0.48), v)
        fixed = apply_tv_sol_pastel_satsuei(grad)
        rep = audit_boutique_clean_cel_quality([fixed])
        self.assertNotIn("dirty_dark_threshold_blotch", rep["defects"], rep)
        self.assertLess(rep["dark_blotch_discontinuity"], 0.115)

        # Synthetic dark chalkboard (all black/near-black) must NOT receive brown paint shift.
        chalk = np.full((32, 32, 3), (18, 20, 24), dtype=np.uint8)
        chalk_out = apply_tv_sol_pastel_satsuei(chalk)
        # Blue channel remains >= red channel (no rusty brown flip).
        self.assertGreaterEqual(int(chalk_out[16, 16, 2]), int(chalk_out[16, 16, 0]))

        # Hard val<=0.36 brown-paint cliff explicitly fails dirty_dark_threshold_blotch.
        cliff = _boutique_plate()
        cliff[28:48, 6:36] = (32, 46, 92)
        cliff[48:68, 6:36] = (68, 52, 46)
        bad_rep = audit_boutique_clean_cel_quality([cliff])
        self.assertIn("dirty_dark_threshold_blotch", bad_rep["defects"])

        # Pre-fix val<=0.36 brown-blotch step with |dV| ~= 0.13 (<= 0.14) must be caught.
        cliff_dv13 = _boutique_plate()
        cliff_dv13[28:48, 6:36] = (18, 22, 92)    # val ~= 0.361, sat ~= 0.804, Y ~= 28.8
        cliff_dv13[48:68, 6:36] = (54, 42, 60)    # val ~= 0.235, |dV| ~= 0.126 (<= 0.14), |dY| ~= 18.8 (<= 20)
        self.assertIn("dirty_dark_threshold_blotch", audit_boutique_clean_cel_quality([cliff_dv13])["defects"])

        # Clean adjacent dark navy cloak + dark crimson cape (both rich dark flats) must PASS.
        cloak = _boutique_plate()
        cloak[26:66, 6:22] = (24, 38, 86)
        cloak[26:66, 22:38] = (86, 28, 36)
        self.assertNotIn("dirty_dark_threshold_blotch", audit_boutique_clean_cel_quality([cloak])["defects"])

        # C1 tanh soft-ceiling keeps (34, 28, 50) & (58, 48, 84) strictly <= s_lim=0.33 and self-audit clean.
        for rgb in ((34, 28, 50), (58, 48, 84)):
            patch = _boutique_plate()
            patch[18:56, 40:64] = rgb
            out_p = apply_tv_sol_pastel_satsuei(patch)
            from koma_h3.v3.design._pixel_common import rgb_to_hsv_np
            _, s_out, _ = rgb_to_hsv_np(out_p.astype(np.float32) / 255.0, hue_scale=6.0)
            self.assertLessEqual(float(np.median(s_out[20:54, 42:62])), 0.33 + 1e-3, rgb)

    def test_boutique_selective_chroma_bloom_and_purify_order(self) -> None:
        import cv2
        import numpy as np
        # Muddy yellow white-point over clean shadow toe, muted BG, and vivid accent.
        raw = _boutique_plate()
        raw[4:24, 4:38] = (246, 232, 168)
        graded = apply_boutique_selective_chroma_cel(raw, bloom_strength=0.12)
        self.assertEqual(graded.dtype, np.uint8)
        rep = audit_boutique_clean_cel_quality([graded])
        self.assertTrue(rep["passed"], rep)
        self.assertLessEqual(rep["white_point_sat"], 0.14)
        self.assertGreaterEqual(rep["selective_chroma_ratio"], 1.30)

        # Crisp dark ink contour stays protected under float32 bloom (top-layer ink).
        dark_in = _boutique_plate()
        dark_in[18:22, 10:26] = (8, 8, 10)
        dark_in[10:18, 10:26] = (250, 250, 250)
        bloomed = apply_boutique_selective_chroma_cel(dark_in, bloom_strength=0.25)
        self.assertLess(int(bloomed[20, 18].mean()), 28)

        # Running cel_purify_v3 AFTER boutique grade keeps edges crisp; Gaussian blur after fails.
        pur = purify_cel_frame(graded)
        self.assertTrue(audit_boutique_clean_cel_quality([pur])["passed"])
        blur = cv2.GaussianBlur(pur, (0, 0), 2.4)
        self.assertIn("blurry_degraded_cel_edges", audit_boutique_clean_cel_quality([blur])["defects"])

        # Milky elevated shadow floor detected.
        milky = np.full((48, 64, 3), (120, 128, 138), dtype=np.uint8)
        milky[12:36, 20:44] = (54, 178, 224)
        self.assertIn("milky_elevated_shadow_floor", audit_boutique_clean_cel_quality([milky])["defects"])

        # Milky frames (luma_p05=45 and 64) recover into luma_p05_band and pass even after purify_cel_frame.
        for bg_v in (45, 64):
            mlk = np.full((72, 96, 3), (bg_v, bg_v + 4, bg_v + 10), dtype=np.uint8)
            mlk[6:20, 8:28] = (242, 244, 248)
            mlk[22:50, 44:60] = (46, 178, 224)
            m_g = apply_boutique_selective_chroma_cel(mlk, bloom_strength=0.10)
            m_p = purify_cel_frame(m_g)
            m_rep = audit_boutique_clean_cel_quality([m_p])
            self.assertTrue(m_rep["passed"], f"bg_v={bg_v}: {m_rep}")

        # Clean blue sky + pure white cloud passes white-point gate while muddy yellow still fails.
        sky = _boutique_plate()
        sky[0:22, :] = (120, 195, 248)
        sky[4:16, 10:34] = (246, 246, 248)
        self.assertNotIn("muddy_tinted_white_point", audit_boutique_clean_cel_quality([sky])["defects"])
        mud = _boutique_plate()
        mud[4:24, 4:38] = (246, 232, 168)
        self.assertIn("muddy_tinted_white_point", audit_boutique_clean_cel_quality([mud])["defects"])

        # Crushed black shadow floor, oversaturated clipped focal chroma, and muted fg_mask lift + validation.
        crushed = _boutique_plate(); crushed[18:56, 40:64] = (0, 0, 0)
        self.assertIn("crushed_black_shadow_floor", audit_boutique_clean_cel_quality([crushed])["defects"])
        neon = _boutique_plate(); neon[22:50, 44:60] = (0, 255, 255)
        self.assertIn("oversaturated_clipped_focal_chroma", audit_boutique_clean_cel_quality([neon])["defects"])
        fg_m = np.zeros((72, 96), dtype=np.float32); fg_m[22:50, 44:60] = 1.0
        muted_fg = _boutique_plate(); muted_fg[22:50, 44:60] = (100, 112, 122)  # sat ~ 0.18
        lifted_fg = apply_boutique_selective_chroma_cel(muted_fg, fg_mask=fg_m, bloom_strength=0.0)
        self.assertGreater(int(lifted_fg[35, 50, 2] - lifted_fg[35, 50, 0]), int(muted_fg[35, 50, 2] - muted_fg[35, 50, 0]) - 2)
        for bad_fg in (np.zeros((10, 10)), np.full((72, 96), 1.5, dtype=np.float32), np.full((72, 96), -0.2, dtype=np.float32)):
            with self.subTest(bad_fg_shape=bad_fg.shape), self.assertRaises(ValueError):
                apply_boutique_selective_chroma_cel(raw, fg_mask=bad_fg)

        # JSON integer RGB (3D single-frame & 4D list) accepted cleanly; out-of-range rejected.
        self.assertTrue(audit_boutique_clean_cel_quality(graded.astype(np.int64))["passed"])
        self.assertTrue(audit_boutique_clean_cel_quality(graded.tolist())["passed"])
        with self.assertRaises(ValueError):
            audit_boutique_clean_cel_quality(np.full((16, 16, 3), 300, dtype=np.int64))

        # Mixed [uint8, float32] ndarray sequence must still be rejected by _normalize_frame_seq.
        with self.assertRaises(ValueError):
            audit_boutique_clean_cel_quality([graded, graded.astype(np.float32) / 255.0])

        # Float [0, 1] input preserves float32 dtype; strict validation rejects NaN/bool.
        flt_out = apply_boutique_selective_chroma_cel(raw.astype(np.float32) / 255.0)
        self.assertEqual(flt_out.dtype, np.float32)
        for bad_kw in ({"luma_p05_band": (30.0, 10.0)}, {"max_white_point_sat": float("nan")}, {"max_edge_10_90_px": True}):
            with self.subTest(bad_kw=bad_kw), self.assertRaises(ValueError):
                BoutiqueCleanCelSpec(**bad_kw)  # type: ignore[arg-type]

    def test_hitstop_clash_accent_damped_shake(self) -> None:
        import numpy as np
        seq = _kinetic_clip(n=6)
        out = apply_sakuga_hitstop_and_clash_accent(seq, impact_frame_idx=3, hold_frames=3, shake_px=4, clash_boost=0.22)
        self.assertEqual(len(out), 8)
        self.assertEqual(out[0].dtype, np.uint8)
        # Held impact frame differs from original due to cool rim clash accent & shake.
        self.assertFalse(np.array_equal(out[3], seq[3]))
        # Subsequent frame matches untouched post-impact sequence frame.
        self.assertTrue(np.array_equal(out[6], seq[4]))
        for bad_kw in ({"impact_frame_idx": 9}, {"hold_frames": 6}, {"shake_px": -1}, {"clash_boost": 0.9}):
            kw = {"impact_frame_idx": 2, "hold_frames": 3, "shake_px": 2, "clash_boost": 0.15}
            kw.update(bad_kw)
            with self.subTest(bad_kw=bad_kw), self.assertRaises(ValueError):
                apply_sakuga_hitstop_and_clash_accent(seq, **kw)


class TestPhase12SakugaActionContinuity(unittest.TestCase):
    def test_action_plan_audit_and_validation(self) -> None:
        ok = SakugaSequenceSpec(
            sequence_id="duel_01",
            cuts=(
                ActionCutSpec("C1", trim_head_frames=4, trim_tail_frames=16, hotspot_dist_norm=0.18, vector_cos=0.72, cut_mode="flow", effective_fps=20.0, subject_height_ratio=0.52),
                ActionCutSpec("C2", trim_head_frames=6, trim_tail_frames=18, hotspot_dist_norm=0.12, vector_cos=-0.80, cut_mode="clash", effective_fps=14.0, subject_height_ratio=0.18, is_brief_wide_silhouette=True),
                ActionCutSpec("C3", trim_head_frames=5, trim_tail_frames=17, hotspot_dist_norm=0.15, vector_cos=0.70, cut_mode="flow", effective_fps=18.0, subject_height_ratio=0.60),
            ),
        )
        ok_rep = audit_sakuga_action_plan(ok)
        self.assertTrue(ok_rep["passed"], ok_rep)
        self.assertEqual(ok_rep["failed_cut_ids"], [])

        bad = SakugaSequenceSpec(
            sequence_id="duel_bad",
            cuts=(
                ActionCutSpec("B1", trim_head_frames=1, trim_tail_frames=6, hotspot_dist_norm=0.45, vector_cos=-0.1, cut_mode="flow", effective_fps=5.0, subject_height_ratio=0.15, smear_frames=4, impact_flash_cooldown_frames=3),
            ),
        )
        bad_rep = audit_sakuga_action_plan(bad)
        self.assertFalse(bad_rep["passed"])
        for code in (
            "missing_kinetic_head_or_tail_trim",
            "broken_action_eye_trace_jump",
            "action_momentum_vector_break",
            "choppy_low_fps_action_cadence",
            "low_pixel_density_face_blur_risk",
            "unsafe_or_sloppy_impact_flash",
        ):
            self.assertIn(code, bad_rep["defects"], bad_rep["defects"])

        # Wide-silhouette & non-kinetic bypass caps plus sequence fps consistency.
        wide_abuse = SakugaSequenceSpec("w", tuple(ActionCutSpec(f"W{i}", subject_height_ratio=0.12, is_brief_wide_silhouette=True) for i in range(3)))
        self.assertIn("low_pixel_density_face_blur_risk", audit_sakuga_action_plan(wide_abuse)["defects"])
        nokinetic = SakugaSequenceSpec("nk", (ActionCutSpec("N1", is_kinetic=False, trim_head_frames=0, trim_tail_frames=0),))
        self.assertIn("insufficient_kinetic_action_cuts", audit_sakuga_action_plan(nokinetic)["defects"])
        self.assertTrue(audit_sakuga_action_plan(SakugaSequenceSpec("f60", (ActionCutSpec("F1", effective_fps=30.0),), fps=60.0))["passed"])
        f12_bad = audit_sakuga_action_plan(SakugaSequenceSpec("f12", (ActionCutSpec("F1", effective_fps=24.0),), fps=12.0))
        self.assertIn("effective_fps_exceeds_sequence_fps", f12_bad["defects"])
        f5_bad = audit_sakuga_action_plan(SakugaSequenceSpec("f5", (ActionCutSpec("F1", effective_fps=5.0),), fps=5.0))
        self.assertIn("choppy_low_fps_action_cadence", f5_bad["defects"])

        with self.assertRaises(ValueError):
            SakugaSequenceSpec(sequence_id="dup", cuts=(ActionCutSpec("X"), ActionCutSpec("X")))
        with self.assertRaises(ValueError):
            audit_sakuga_action_plan({"sequence_id": "x"})
        with self.assertRaises(ValueError):
            ActionCutSpec("Z", effective_fps=True)  # type: ignore[arg-type]

    def test_velocity_trimmer_and_dead_cut_momentum_pixels(self) -> None:
        import numpy as np
        # Long clip with sluggish head (8f) and tail braking (20f).
        clip = _kinetic_clip(n=48, x_start=6, step=4, y0=20, dead_head=8, dead_tail=20)
        trimmed, telem = trim_clip_head_tail_by_velocity(clip, min_head=4, max_head=10, min_tail=14, max_tail=26, min_keep_frames=12)
        self.assertGreaterEqual(len(trimmed), 12)
        self.assertGreaterEqual(telem["trimmed_head"], 4)
        self.assertGreaterEqual(telem["trimmed_tail"], 14)

        # Short clip clamps gracefully to min_keep_frames without crash.
        short = _kinetic_clip(n=10)
        s_out, s_tel = trim_clip_head_tail_by_velocity(short, min_keep_frames=12)
        self.assertEqual(len(s_out), 10)
        self.assertEqual(s_tel["trimmed_head"], 0)
        self.assertEqual(s_tel["trimmed_tail"], 0)

        # Near-zero 0.002 MAD dead cut fails cut momentum audit; active clips pass.
        dead_a = [np.full((64, 96, 3), (42, 48, 62), dtype=np.uint8) for _ in range(8)]
        dead_b = [np.full((64, 96, 3), (42, 48, 62), dtype=np.uint8) for _ in range(8)]
        d_rep = audit_sakuga_cut_momentum_pixels([dead_a, dead_b])
        self.assertFalse(d_rep["passed"])
        self.assertIn("dead_tail_braking_at_cut_out", d_rep["defects"])
        self.assertIn("dead_startup_inertia_at_cut_in", d_rep["defects"])
        self.assertIn("low_mid_motion_cut_continuity", d_rep["defects"])

        # Large 32x34 flat-block jump (>15% frame area) caught; aligned on-2s clips with hold boundary pass.
        big_a = []; big_b = []
        for t in range(8):
            fa = np.full((64, 96, 3), (40, 44, 56), dtype=np.uint8); fb = fa.copy()
            xa = 2 + t * 2; xb = 58 + (t % 4) * 2
            fa[2:34, xa : xa + 34] = (210, 224, 244)
            fb[30:62, xb : xb + 34] = (210, 224, 244)
            big_a.append(fa); big_b.append(fb)
        self.assertIn("broken_pixel_eye_trace_across_cut", audit_sakuga_cut_momentum_pixels([big_a, big_b])["defects"])

        on2_a = []; on2_b = []
        for t in range(8):
            idx = (t // 2) * 2
            fa = np.full((64, 96, 3), (42, 48, 62), dtype=np.uint8); fb = fa.copy()
            fa[20:40, 20 + idx * 3 : 38 + idx * 3] = (210, 228, 248)
            fb[20:40, 32 + idx * 3 : 50 + idx * 3] = (210, 228, 248)
            on2_a.append(fa); on2_b.append(fb)
        self.assertTrue(audit_sakuga_cut_momentum_pixels([on2_a, on2_b])["passed"])

        # end < start guard on short-ish clip with high min_head + min_tail, and intra-clip shape mismatch.
        sh20 = _kinetic_clip(n=20, dead_head=8, dead_tail=10)
        sh_tr, _ = trim_clip_head_tail_by_velocity(sh20, min_head=4, max_head=10, min_tail=14, max_tail=26, min_keep_frames=12)
        self.assertGreaterEqual(len(sh_tr), 12)
        with self.assertRaises(ValueError):
            trim_clip_head_tail_by_velocity([np.zeros((16, 16, 3), dtype=np.uint8), np.zeros((20, 20, 3), dtype=np.uint8)])

        ca = _kinetic_clip(n=10, x_start=18, step=3, y0=22)
        cb = _kinetic_clip(n=10, x_start=45, step=3, y0=22)
        ok_rep = audit_sakuga_cut_momentum_pixels([ca, cb])
        self.assertTrue(ok_rep["passed"], ok_rep)

    def test_qa_cli_preset_cinema_section_and_hygiene(self) -> None:
        qa_py = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        preset_p = str(REPO_ROOT / "presets" / "frieren_clean_sakuga_v1" / "preset.json")
        pr = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--preset", preset_p, "--apache-only", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(pr.returncode, 0, pr.stdout + pr.stderr)
        self.assertTrue(json.loads(pr.stdout)["passed"])

        with tempfile.TemporaryDirectory() as td:
            cn_p = Path(td) / "cn.json"
            cn_p.write_text(json.dumps({
                "boutique_clean_cel": apply_boutique_selective_chroma_cel(_boutique_plate(), bloom_strength=0.10).tolist(),
                "sakuga_continuity": {
                    "sequence_id": "ok_seq",
                    "cuts": [{"cut_id": "C1", "trim_head_frames": 5, "trim_tail_frames": 18, "hotspot_dist_norm": 0.14, "vector_cos": 0.78, "effective_fps": 18.0}],
                }
            }, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            cr = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--cinema-narrative", str(cn_p), "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(cr.returncode, 0, cr.stdout + cr.stderr)
            sec_run = json.loads(cr.stdout)["checks"][0]["sections_run"]
            self.assertIn("boutique_clean_cel", sec_run)
            self.assertIn("sakuga_continuity", sec_run)

        # production_preflight runs optional sakuga_continuity defect cleanly.
        b_rep = audit_production_bundle_preflight({
            "sakuga_continuity": {
                "sequence_id": "bad_seq",
                "cuts": [{"cut_id": "C1", "trim_head_frames": 0, "trim_tail_frames": 0, "effective_fps": 5.0}],
            }
        })
        self.assertIn("missing_kinetic_head_or_tail_trim", b_rep["defects"])
        self.assertIn("choppy_low_fps_action_cadence", b_rep["defects"])

        # Zero heavy top-level imports & pure UTF-8 LF hygiene.
        banned = {"torch", "cv2", "numpy", "scipy", "PIL", "onnxruntime"}
        for rel in (
            "koma_h3/v3/satsuei/boutique_clean_cel_v3.py",
            "koma_h3/v3/design/sakuga_action_continuity.py",
            "koma_h3/v3/design/tv_sol_pastel_craft.py",
            "benchmarks/koma_bench/v065_clean_sakuga_fixtures.py",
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
