# SPDX-License-Identifier: Apache-2.0
"""Phase 11 v0.6.4 tests: TV slice-of-life pastel craft, diegetic homography inserts, BG-lock, zero-BGM room tone."""
from __future__ import annotations

import ast
import json
from copy import deepcopy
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

from koma_h3.v3.audio import comedy_mix_spec
from koma_h3.v3.audio.comedy_mix_spec import FoleyMassCueSpec, build_comedy_audio_mix_plan, validate_comedy_audio_mix_plan
from koma_h3.v3.design import (
    TvSolPastelSpec,
    apply_tv_sol_pastel_satsuei,
    audit_tv_sol_visual_craft,
    compile_tv_sol_simplified_prompt,
)
from koma_h3.v3.ir.capabilities import ENGINE_CAPABILITY_REGISTRY
from koma_h3.v3.qa import audit_production_bundle_preflight, audit_video_provenance
from koma_h3.v3.satsuei import layered_bg_lock_v3
from koma_h3.v3.satsuei import (
    DiegeticQuadSpec,
    audit_diegetic_insert_authenticity,
    audit_sol_bg_lock_and_cadence,
    composite_diegetic_insert_sequence,
    lock_painted_background_sequence,
    prepare_painted_bg_plate,
    remap_to_sol_cadence,
)


def _bg_plate(h: int = 72, w: int = 96):
    import numpy as np
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 186.0 + 18.0 * (yy / float(h))
    g = 178.0 + 14.0 * (xx / float(w))
    b = 170.0 + 12.0 * (1.0 - yy / float(h))
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)


class TestPhase11DiegeticAndBgLock(unittest.TestCase):
    def test_diegetic_insert_composite_and_authenticity(self) -> None:
        import numpy as np
        plate = _bg_plate()
        ui0 = np.full((24, 32, 3), (218, 228, 238), dtype=np.uint8)
        ui1 = ui0.copy(); ui1[6:18, 8:24] = (92, 168, 208)
        quad = ((18.0, 14.0), (62.0, 12.0), (64.0, 50.0), (16.0, 52.0))
        spec = DiegeticQuadSpec(quad_px=quad, bg_bokeh_sigma=2.0, bezel_shadow_px=4, glass_sheen_strength=0.14)
        occ = np.zeros((72, 96), dtype=np.float32); occ[30:40, 24:34] = 1.0
        out = composite_diegetic_insert_sequence(plate, [ui0, ui1], spec, occlusion_mask=occ)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].dtype, np.uint8)
        rep = audit_diegetic_insert_authenticity(out, quad)
        self.assertTrue(rep["passed"], rep)
        self.assertLess(rep["quad_area_ratio"], 0.65)

        # Fullscreen flat static card triggers all 3 defects.
        flat = [np.full((72, 96, 3), 240, dtype=np.uint8), np.full((72, 96, 3), 240, dtype=np.uint8)]
        bad = audit_diegetic_insert_authenticity(flat, [(0, 0), (95, 0), (95, 71), (0, 71)])
        self.assertFalse(bad["passed"])
        for code in ("flat_fullscreen_ui_card_detected", "missing_painted_environment_surround", "static_diegetic_insert"):
            self.assertIn(code, bad["defects"], bad["defects"])

        # Strict validation on NaN / bool / collinear quad / bad occlusion mask / alpha range / quad outside frame.
        for bad_kw in ({"ambient_tint_strength": float("nan")}, {"bg_bokeh_sigma": -1.0}, {"bezel_shadow_px": True}, {"ambient_tint_rgb": (256, 0, 0)}):
            with self.subTest(bad_kw=bad_kw), self.assertRaises(ValueError):
                DiegeticQuadSpec(quad_px=quad, **bad_kw)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DiegeticQuadSpec(quad_px=((0, 0), (10, 0), (20, 0), (30, 0)))
        with self.assertRaises(ValueError):
            composite_diegetic_insert_sequence(plate, [ui0], spec, occlusion_mask=np.zeros((10, 10)))
        bad_occ = np.zeros((72, 96), dtype=np.float32); bad_occ[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            composite_diegetic_insert_sequence(plate, [ui0], spec, occlusion_mask=bad_occ)
        occ_u8 = np.zeros((72, 96), dtype=np.uint8); occ_u8[20:45, 20:55] = 255
        out_u8_occ = composite_diegetic_insert_sequence(plate, [ui0, ui1], spec, occlusion_mask=occ_u8)
        self.assertEqual(out_u8_occ[0].dtype, np.uint8)
        # Integer 255 occlusion should preserve the bokeh base plate pixel inside the occluded screen patch.
        self.assertTrue(np.array_equal(out_u8_occ[0][32, 36], out_u8_occ[1][32, 36]))
        with self.assertRaises(ValueError):
            audit_diegetic_insert_authenticity(out, ((True, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)))
        far_rep = audit_diegetic_insert_authenticity(out, ((200.0, 200.0), (240.0, 200.0), (240.0, 240.0), (200.0, 240.0)))
        self.assertFalse(far_rep["passed"])
        self.assertIn("quad_outside_frame", far_rep["defects"])
        for bad_alpha in (-0.1, 2.0, 300.0):
            ui_ba = np.full((16, 16, 4), 0.5, dtype=np.float32); ui_ba[..., 3] = bad_alpha
            with self.subTest(bad_alpha=bad_alpha), self.assertRaises(ValueError):
                composite_diegetic_insert_sequence(plate, [ui_ba], spec)

    def test_bg_lock_sol_cadence_and_static_safety(self) -> None:
        import numpy as np
        yy, xx = np.indices((72, 96))
        checker = (((yy // 2) + (xx // 2)) % 2) * 180 + 40
        busy = np.stack([checker, checker, checker], axis=-1).astype(np.uint8)
        soft, telem_p = prepare_painted_bg_plate(busy, bokeh_sigma=4.0, max_bg_lap_var=45.0)
        self.assertLess(telem_p["lap_var_after"], telem_p["lap_var_before"])

        # All-static clip must not raise ZeroDivisionError; enforces ef_lo unless intentional tome hold.
        self.assertFalse(hasattr(layered_bg_lock_v3, "_luma_u8"))
        st_def = audit_sol_bg_lock_and_cadence([soft] * 8, fps=24.0)
        self.assertFalse(st_def["passed"])
        self.assertIn("below_min_effective_fps", st_def["defects"])
        self.assertIn("border_proxy_bg_lock_without_fg_masks", st_def["warnings"])
        st_rep = audit_sol_bg_lock_and_cadence([soft] * 8, fps=24.0, allow_static_tome_hold=True)
        self.assertTrue(st_rep["passed"], st_rep)

        # Viscous 24fps drift fails; remapping to on-3s + locking BG passes.
        plate = _bg_plate()
        raw: list[object] = []; masks: list[object] = []
        rng = np.random.default_rng(3)
        for t in range(24):
            fr = np.clip(plate.astype(np.int16) + rng.integers(-12, 13, size=plate.shape, dtype=np.int16), 0, 255).astype(np.uint8)
            mk = np.zeros(plate.shape[:2], dtype=np.float32)
            x0 = 14 + t * 2
            fr[18:54, x0:x0 + 22] = (110, 140, 175)
            mk[18:54, x0:x0 + 22] = 1.0
            raw.append(fr); masks.append(mk)
        bad_rep = audit_sol_bg_lock_and_cadence(raw, fps=24.0, fg_masks=masks)
        self.assertFalse(bad_rep["passed"])
        self.assertEqual(bad_rep["warnings"], [])
        for code in ("boiling_background_unanchored", "viscous_high_fps_ai_drift", "insufficient_on3s_tome_economy", "flat_jelly_motion_curve"):
            self.assertIn(code, bad_rep["defects"], bad_rep["defects"])

        locked, lt = lock_painted_background_sequence(raw, plate, fg_alpha_masks=masks, feather_px=1)
        self.assertGreaterEqual(lt["adj_bg_lock_pct"], 0.97)
        locked0, lt0 = lock_painted_background_sequence(raw, plate, fg_alpha_masks=masks, feather_px=0)
        self.assertEqual(lt0["adj_bg_lock_pct"], 1.0)
        remapped, rt = remap_to_sol_cadence(locked, fps=24.0, target_on3s_share=0.65)
        rm_masks = [masks[idx] for idx in rt["selected_indices"]]
        clean_rep = audit_sol_bg_lock_and_cadence(remapped, fps=24.0, fg_masks=rm_masks)
        self.assertTrue(clean_rep["passed"], clean_rep)

        # Uniform-velocity drift (p85 == median) must remap to on-3s and pass audit.
        uni_frames: list[object] = []; uni_masks: list[object] = []
        for t in range(24):
            fr = plate.copy(); mk = np.zeros(plate.shape[:2], dtype=np.float32)
            x0 = 10 + t * 2
            fr[18:54, x0:x0 + 20] = (120, 148, 178); mk[18:54, x0:x0 + 20] = 1.0
            uni_frames.append(fr); uni_masks.append(mk)
        uni_rem, uni_rt = remap_to_sol_cadence(uni_frames, fps=24.0, target_on3s_share=0.65)
        self.assertGreaterEqual(uni_rt["on3s_or_tome_share"], 0.65)
        self.assertTrue(audit_sol_bg_lock_and_cadence(uni_rem, fps=24.0, fg_masks=[uni_masks[idx] for idx in uni_rt["selected_indices"]])["passed"])

        # Empty adj_locks returns 0.0 (not tautological 1.0), and sparse jitter without fg_masks is not dilated.
        _, lt_one = lock_painted_background_sequence([plate], plate)
        self.assertEqual(lt_one["adj_bg_lock_pct"], 0.0)
        _, lt_full_fg = lock_painted_background_sequence([plate, plate], plate, fg_alpha_masks=[np.ones(plate.shape[:2], dtype=np.float32)] * 2)
        self.assertEqual(lt_full_fg["adj_bg_lock_pct"], 0.0)
        jit_rng = np.random.default_rng(7)
        jitter_seq: list[object] = []
        for _ in range(6):
            jf = plate.copy()
            hits = jit_rng.random(plate.shape[:2]) < 0.08
            jf[hits] = np.clip(jf[hits].astype(np.int16) + 18, 0, 255).astype(np.uint8)
            jitter_seq.append(jf)
        _, lt_jit = lock_painted_background_sequence(jitter_seq, plate, fg_alpha_masks=None)
        self.assertGreaterEqual(lt_jit["mean_bg_pixel_share"], 0.90)

        with self.assertRaises(ValueError):
            audit_sol_bg_lock_and_cadence([plate] * 2)
        with self.assertRaises(ValueError):
            audit_sol_bg_lock_and_cadence([plate] * 6, fps=True)  # type: ignore[arg-type]


class TestPhase11PastelProvenanceRoomToneAndCLI(unittest.TestCase):
    def test_tv_sol_pastel_satsuei_prompt_and_audit(self) -> None:
        import numpy as np
        bad = np.full((72, 96, 3), (6, 4, 14), dtype=np.uint8)
        bad[16:56, 30:66] = (255, 20, 190)
        bad[20:32, 36:56] = (10, 250, 240)
        b_rep = audit_tv_sol_visual_craft([bad])
        self.assertFalse(b_rep["passed"])
        self.assertIn("sol_oversaturated_gacha_palette", b_rep["defects"])
        self.assertIn("sol_crushed_shadow_floor", b_rep["defects"])

        # Pastel transform lifts shadow floor, caps sat_p90 <= 0.53, and keeps warm ink sat <= 0.35.
        img = _bg_plate()
        img[18:62, 54:80] = (146, 168, 186)
        img[18:22, 54:80] = (4, 6, 58)
        img[24:38, 60:74] = (255, 20, 190)
        graded = apply_tv_sol_pastel_satsuei(img)
        c_rep = audit_tv_sol_visual_craft([graded])
        self.assertTrue(c_rep["passed"], c_rep)
        self.assertLessEqual(c_rep["hsv_sat_p90"], 0.53 + 1e-3)
        self.assertLessEqual(c_rep["ink_sat_median"], 0.35)

        # Shadow pixels at exact val=0.341 (inside [0.32, 0.35]) fail ungraded and pass after step-3 desaturation.
        sh34 = _bg_plate()
        sh34[18:62, 54:80] = (12, 42, 87)  # HSV val ~= 0.341, sat ~= 0.862, BT.601 luma ~= 38.2 (no step-1 lift)
        self.assertIn("sol_neon_ink_saturation", audit_tv_sol_visual_craft([sh34])["defects"])
        sh34_graded = apply_tv_sol_pastel_satsuei(sh34)
        sh34_rep = audit_tv_sol_visual_craft([sh34_graded])
        self.assertTrue(sh34_rep["passed"], sh34_rep)
        self.assertLessEqual(sh34_rep["shadow_sat_median"], 0.35)
        self.assertGreater(sh34_rep["shadow_sat_median"], 0.0)

        # Custom luma_p05_band=(40.0, 48.0) lifts crushed interior shadow strictly into band and passes self-audit.
        c_toe = _bg_plate()
        c_toe[18:62, 54:80] = (8, 8, 8)
        custom_spec = TvSolPastelSpec(luma_p05_band=(40.0, 48.0))
        toe_rep = audit_tv_sol_visual_craft([apply_tv_sol_pastel_satsuei(c_toe, custom_spec)], spec=custom_spec)
        self.assertTrue(toe_rep["passed"], toe_rep)
        self.assertGreaterEqual(toe_rep["luma_p05"], 40.0)
        self.assertLessEqual(toe_rep["luma_p05"], 48.0)

        # Prompt linter rejects unnegated & conjunction/whitespace bypasses of gacha tokens, allows negated ones.
        for bad_char in (
            "girl with sparkling jewel eyes and intricate lace",
            "no glare but sparkling jewel eyes",
            "sparkling  jewel eyes",
            "sparkling\tjewel eyes",
            "no sparkling jewel eyes and sparkling jewel eyes",
            "no hat with sparkling jewel eyes",
        ):
            with self.subTest(bad_char=bad_char):
                p_bad = compile_tv_sol_simplified_prompt(character_clause=bad_char, action_clause="drinks tea", setting_clause="quiet cafe")
                self.assertFalse(p_bad["passed"], bad_char)
                self.assertIn("gacha_overdetail_prompt_violation", p_bad["defects"])
        p_ok = compile_tv_sol_simplified_prompt(character_clause="girl in plain cardigan, no sparkling jewel eyes", action_clause="drinks tea", setting_clause="quiet sunlit classroom")
        self.assertTrue(p_ok["passed"], p_ok)

        with self.assertRaises(ValueError):
            TvSolPastelSpec(sat_p90_band=(0.8, 0.2))

    def test_real_video_gate_diegetic_inserts_and_zero_bgm_roomtone(self) -> None:
        base_v = {"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": False}
        di_ok = {"render_source": "diegetic_homography_insert", "backend_id": "diegetic_homography_insert", "used_fallback": False, "quad_area_ratio": 0.28, "has_painted_plate": True}
        di_bad = {"render_source": "diegetic_homography_insert", "backend_id": "diegetic_homography_insert", "used_fallback": False, "quad_area_ratio": 0.85, "has_painted_plate": False}

        # Registered Apache-2.0 backend & strict allowlist on diegetic_homography_insert.
        self.assertIn("diegetic_homography_insert", ENGINE_CAPABILITY_REGISTRY)
        self.assertEqual(ENGINE_CAPABILITY_REGISTRY["diegetic_homography_insert"]["spdx"], "Apache-2.0")
        self.assertEqual(ENGINE_CAPABILITY_REGISTRY["diegetic_homography_insert"]["license_class"], "permissive")
        di_evil = {"render_source": "diegetic_homography_insert", "backend_id": "evil_gpl_backend", "used_fallback": False, "quad_area_ratio": 0.28, "has_painted_plate": True}
        evil_rep = audit_video_provenance([base_v, di_evil], allow_diegetic_inserts=True)
        self.assertFalse(evil_rep["passed"])
        self.assertIn("diegetic_insert_invalid_metadata", evil_rep["defects"])
        self.assertIn("non_diffusion_backend_in_final_video", evil_rep["defects"])

        # Default allow_diegetic_inserts=False stays 100% strict.
        self.assertFalse(audit_video_provenance([base_v, di_ok])["passed"])
        self.assertTrue(audit_video_provenance([base_v, base_v, base_v, di_ok], allow_diegetic_inserts=True)["passed"])
        self.assertIn("diegetic_insert_invalid_metadata", audit_video_provenance([base_v, di_bad], allow_diegetic_inserts=True)["defects"])
        self.assertIn("diegetic_insert_ratio_exceeded", audit_video_provenance([base_v, di_ok], allow_diegetic_inserts=True, max_diegetic_insert_ratio=0.35)["defects"])
        self.assertFalse(audit_video_provenance([{"render_source": "svg_canvas_2d", "backend_id": "svg_canvas_2d"}], allow_diegetic_inserts=True)["passed"])
        with self.assertRaises(ValueError):
            audit_video_provenance([base_v], allow_diegetic_inserts="yes")  # type: ignore[arg-type]

        # zero_bgm_roomtone mode enforces -48..-24 dBFS, forbids has_bgm_bed=True, and checks <3 cuts.
        self.assertIn("VALID_SOUNDSCAPE_MODES", comedy_mix_spec.__all__)
        tl = [{"id": f"S{i}", "duration_s": 2.0} for i in range(5)]
        legacy = build_comedy_audio_mix_plan(tl, has_bgm_bed=False, tail_fade_s=0.8)
        self.assertIn("missing_bgm_glue_for_multicut", legacy["validation"]["defects"])
        rt_bad = build_comedy_audio_mix_plan(tl, has_bgm_bed=False, soundscape_mode="zero_bgm_roomtone", has_continuous_room_tone=False, room_tone_dbfs=-18.0, tail_fade_s=0.8)
        for code in ("zero_bgm_missing_room_tone_bed", "zero_bgm_room_tone_level_out_of_range", "zero_bgm_insufficient_foley_anchors"):
            self.assertIn(code, rt_bad["validation"]["defects"], rt_bad["validation"]["defects"])
        rt_46 = build_comedy_audio_mix_plan(
            tl, has_bgm_bed=False, soundscape_mode="zero_bgm_roomtone",
            has_continuous_room_tone=True, room_tone_dbfs=-46.0,
            foley_cues=[FoleyMassCueSpec("kettle", 1.0, 1.4), FoleyMassCueSpec("mug", 5.0, 5.4)],
            tail_fade_s=0.8,
        )
        self.assertTrue(rt_46["validation"]["passed"], rt_46["validation"])
        rt_50 = build_comedy_audio_mix_plan(
            tl, has_bgm_bed=False, soundscape_mode="zero_bgm_roomtone",
            has_continuous_room_tone=True, room_tone_dbfs=-50.0,
            foley_cues=[FoleyMassCueSpec("kettle", 1.0, 1.4), FoleyMassCueSpec("mug", 5.0, 5.4)],
            tail_fade_s=0.8,
        )
        self.assertIn("zero_bgm_room_tone_level_out_of_range", rt_50["validation"]["defects"])
        rt_contra = build_comedy_audio_mix_plan(
            tl, has_bgm_bed=True, soundscape_mode="zero_bgm_roomtone",
            has_continuous_room_tone=True, room_tone_dbfs=-34.0,
            foley_cues=[FoleyMassCueSpec("kettle", 1.0, 1.4), FoleyMassCueSpec("mug", 5.0, 5.4)],
            tail_fade_s=0.8,
        )
        self.assertIn("zero_bgm_contradicts_bgm_bed", rt_contra["validation"]["defects"])
        rt_short = build_comedy_audio_mix_plan(
            [{"id": "S0", "duration_s": 2.0}, {"id": "S1", "duration_s": 2.0}],
            has_bgm_bed=False, soundscape_mode="zero_bgm_roomtone",
            has_continuous_room_tone=False, tail_fade_s=0.6,
        )
        self.assertIn("zero_bgm_missing_room_tone_bed", rt_short["validation"]["defects"])
        self.assertIn("zero_bgm_room_tone_level_out_of_range", rt_short["validation"]["defects"])
        with self.assertRaises(ValueError):
            validate_comedy_audio_mix_plan({**rt_46, "soundscape_mode": "invalid"})

    def test_qa_cli_preset_and_allow_diegetic_inserts_flag(self) -> None:
        qa_py = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        preset_p = str(REPO_ROOT / "presets" / "nichijou_pastel_tv_cel_v1" / "preset.json")
        pr = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--preset", preset_p, "--apache-only", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(pr.returncode, 0, pr.stdout + pr.stderr)
        self.assertTrue(json.loads(pr.stdout)["passed"])

        with tempfile.TemporaryDirectory() as td:
            prov_p = Path(td) / "prov.json"
            prov_p.write_text(json.dumps([
                {"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": False},
                {"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": False},
                {"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": False},
                {"render_source": "diegetic_homography_insert", "backend_id": "diegetic_homography_insert", "used_fallback": False, "quad_area_ratio": 0.3, "has_painted_plate": True},
            ], allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            r_strict = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--provenance", str(prov_p), "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(r_strict.returncode, 1)
            r_ok = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--provenance", str(prov_p), "--allow-diegetic-inserts", "--apache-only", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            evil_p = Path(td) / "prov_evil.json"
            evil_p.write_text(json.dumps([
                {"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": False},
                {"render_source": "diegetic_homography_insert", "backend_id": "evil_gpl_backend", "used_fallback": False, "quad_area_ratio": 0.3, "has_painted_plate": True},
            ], allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            r_evil = subprocess.run([sys.executable, "-X", "utf8", "-B", qa_py, "--provenance", str(evil_p), "--allow-diegetic-inserts", "--apache-only", "--json"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(r_evil.returncode, 1)

        # production_preflight accepts diegetic_homography_insert under apache_only & SG and rejects evil_gpl_backend.
        base_bundle = json.loads((REPO_ROOT / "examples" / "demos" / "beat_pop_mv_demo" / "production_bundle.json").read_text(encoding="utf-8"))
        b_ok = deepcopy(base_bundle)
        b_ok["timeline"][1].update({"render_source": "diegetic_homography_insert", "backend_id": "diegetic_homography_insert", "quad_area_ratio": 0.3, "has_painted_plate": True})
        self.assertTrue(audit_production_bundle_preflight(b_ok, apache_only=True, allow_diegetic_inserts=True)["passed"])
        self.assertTrue(audit_production_bundle_preflight(b_ok, apache_only=False, region="SG", allow_diegetic_inserts=True)["passed"])
        b_evil = deepcopy(base_bundle)
        b_evil["timeline"][1].update({"render_source": "diegetic_homography_insert", "backend_id": "evil_gpl_backend", "quad_area_ratio": 0.3, "has_painted_plate": True})
        evil_b_rep = audit_production_bundle_preflight(b_evil, apache_only=True, allow_diegetic_inserts=True)
        self.assertFalse(evil_b_rep["passed"])
        self.assertIn("diegetic_insert_invalid_metadata", evil_b_rep["defects"])
        self.assertIn("non_apache_backend:evil_gpl_backend", evil_b_rep["defects"])

        # production_preflight rejects non-bool bundle.allow_diegetic_inserts.
        with self.assertRaises(ValueError):
            audit_production_bundle_preflight({"allow_diegetic_inserts": "true"})

    def test_zero_heavy_top_level_imports_phase11(self) -> None:
        banned = {"torch", "cv2", "numpy", "scipy", "PIL", "onnxruntime"}
        for rel in (
            "koma_h3/v3/satsuei/diegetic_insert_compositor_v3.py",
            "koma_h3/v3/satsuei/layered_bg_lock_v3.py",
            "koma_h3/v3/design/tv_sol_pastel_craft.py",
            "benchmarks/koma_bench/v064_tv_sol_fixtures.py",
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
