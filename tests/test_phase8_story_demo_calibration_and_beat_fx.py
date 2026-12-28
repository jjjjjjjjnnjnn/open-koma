# SPDX-License-Identifier: Apache-2.0
"""Phase 8 tests: real-anime calibration, two-act story demo engine, and 60fps beat-FX compositor."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.v3.design.anime_acting_and_staging import audit_anime_motion_fluidity
from koma_h3.v3.design.anime_story_demo import (
    AnimeDemoShotSpec,
    TwoActStoryArcSpec,
    audit_anime_story_demo_arc,
    compile_anime_demo_shot_prompt,
)
from koma_h3.v3.design.anti_slop_gates import audit_centered_portrait_bbox
from koma_h3.v3.design.capsule_recipe import VideoDesignCapsule
from koma_h3.v3.design.lighting_and_cel import audit_cel_saturation_and_cleanliness
from koma_h3.v3.satsuei.beat_fx_compositor_v3 import (
    BeatFxShotSpec,
    audit_beat_fx_edl,
    render_beat_fx_shot,
)
from koma_h3.v3.satsuei.cel_purify_v3 import (
    CelPurifyConfig,
    audit_cel_block_cleanliness,
    purify_cel_frame,
    purify_cel_sequence,
)


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-RFC-8259 token: {tok}")


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _clean_story_arc() -> TwoActStoryArcSpec:
    return TwoActStoryArcSpec(
        primary_location_id="office_cubicle",
        act1_palette_hex=("#1B2A4A", "#2E4057"),
        act2_palette_hex=("#D97A3E", "#F2C14E"),
        pivot_blackout_shot_id="S03",
        reveal_shot_id="S05",
        recurring_props=("coffee_mug",),
        cast_voice_profiles=("lead_calm", "coworker_bright"),
        target_lra_lu=9.1,
        shots=(
            {"shot_id": "S01", "act": 1, "location_id": "office_cubicle", "cadence": "tome", "duration_s": 1.2, "props": ["coffee_mug"]},
            {"shot_id": "S02", "act": 1, "location_id": "office_cubicle", "cadence": "on-1s", "duration_s": 0.9, "props": []},
            {"shot_id": "S03", "act": 1, "location_id": "office_cubicle", "cadence": "tome", "duration_s": 0.8, "is_blackout": True, "props": []},
            {"shot_id": "S04", "act": 2, "location_id": "office_cubicle", "cadence": "on-1s", "duration_s": 1.0, "props": ["coffee_mug"]},
            {"shot_id": "S05", "act": 2, "location_id": "office_cubicle", "cadence": "on-2s", "duration_s": 3.8, "props": ["coffee_mug"]},
        ),
        characters=({"hair_style": "waist_straight"},),
    )


class TestPhase8StoryDemoCalibrationAndBeatFx(unittest.TestCase):
    def test_pillar_a_calibration_and_touka_and_empty_4d(self) -> None:
        import numpy as np

        # Empty 4D array fails cleanly with ValueError (no IndexError).
        with self.assertRaises(ValueError):
            purify_cel_sequence(np.zeros((0, 16, 16, 3), dtype=np.uint8))

        # Touka bloom strictly brightens upper-luma speculars without NaN/Inf.
        cfg0 = CelPurifyConfig(touka_strength=0.0)
        cfg_t = CelPurifyConfig(touka_strength=0.18)
        with self.assertRaises(ValueError):
            CelPurifyConfig(touka_strength=0.5)
        with self.assertRaises(ValueError):
            CelPurifyConfig(touka_strength=True)  # type: ignore[arg-type]
        fr = np.full((64, 64, 3), 60, dtype=np.uint8)
        fr[20:44, 20:44] = (240, 235, 225)
        out0 = purify_cel_frame(fr, cfg0)
        outt = purify_cel_frame(fr, cfg_t)
        self.assertGreater(float(np.mean(outt[17:20, 24:40])), float(np.mean(out0[17:20, 24:40])))

        # Pan clip passes flow-compensated boiling while stationary noisy clip fails.
        scene = np.full((64, 96, 3), 185, dtype=np.uint8)
        scene[12:52, 20:44] = (60, 80, 130)
        pan = [np.roll(scene, t * 2, axis=1) for t in range(4)]
        p_ok = audit_cel_block_cleanliness(pan, flow_compensate_boil=True)
        self.assertNotIn("cel_flat_boiling", p_ok["defects"], p_ok)
        rng = np.random.default_rng(7)
        boil = [np.clip(scene.astype(np.int16) + rng.integers(-4, 5, size=scene.shape), 0, 255).astype(np.uint8) for _ in range(3)]
        b_fail = audit_cel_block_cleanliness(boil, flow_compensate_boil=True)
        self.assertIn("cel_flat_boiling", b_fail["defects"])

        # Halo warn-vs-fail split: 0.18 < ratio <= 0.25 warns; > 0.25 fails.
        edge_fr = np.full((64, 64, 3), 120, dtype=np.uint8)
        edge_fr[20:44, 20:44] = (40, 50, 80)
        edge_fr[18:20, 20:44] = (150, 150, 150)
        h_warn = audit_cel_block_cleanliness([edge_fr], halo_warn_ratio=0.05, max_halo_excess_ratio=0.95)
        self.assertTrue(h_warn["passed"])
        self.assertIn("cel_halo_touka_warning", h_warn["warnings"])

        # Motion mode sakuga_pan_action & diagnostic border symmetry warning.
        sym_pan = [np.roll(scene, t * 2, axis=1) for t in range(12)]
        mp = audit_anime_motion_fluidity(sym_pan, motion_mode="sakuga_pan_action")
        self.assertNotIn("linear_jelly_stiff_motion", mp["defects"])
        self.assertNotIn("dead_center_frontal_twinning", mp["defects"])
        with self.assertRaises(ValueError):
            audit_anime_motion_fluidity(sym_pan, motion_mode="bad_mode")
        # Subject mask forces hard twinning failure when mask is dead-centered symmetric.
        mask = np.zeros((64, 96), dtype=np.uint8)
        mask[16:48, 36:60] = 255
        ms = audit_anime_motion_fluidity(sym_pan, motion_mode="sakuga_pan_action", subject_mask=mask)
        self.assertIn("dead_center_frontal_twinning", ms["defects"])

        # composed_scene=True warns in [62..68) flatness and (0.75..0.85] sat without failing.
        comp = np.full((100, 100, 3), 0.75, dtype=np.float32)
        comp[10:90, 10:40] = (0.85, 0.25, 0.25)
        for y in range(12, 88, 4):
            comp[y:y + 1, 50:92] = (0.15, 0.15, 0.15)
        c_def = audit_cel_saturation_and_cleanliness(comp, composed_scene=False)
        c_ok = audit_cel_saturation_and_cleanliness(comp, composed_scene=True)
        self.assertFalse(c_def["passed"])
        self.assertTrue(c_ok["passed"], c_ok)
        self.assertTrue(c_ok["composed_scene"])

        # centered_portrait_bbox diagnostic_only=True emits warning without subject_mask.
        ctr = np.full((64, 64, 3), 200, dtype=np.uint8)
        ctr[20:44, 20:44] = (40, 50, 80)
        bb_strict = audit_centered_portrait_bbox(ctr, diagnostic_only=False)
        bb_diag = audit_centered_portrait_bbox(ctr, diagnostic_only=True)
        self.assertFalse(bb_strict["passed"])
        self.assertTrue(bb_diag["passed"])
        self.assertIn("centered_portrait_bbox_diagnostic", bb_diag["warnings"])

    def test_pillar_b_story_demo_arc_prompt_and_preset(self) -> None:
        ok = audit_anime_story_demo_arc(_clean_story_arc())
        self.assertTrue(ok["passed"], ok)
        self.assertGreater(ok["warmth_flip"], 0.5)
        self.assertGreaterEqual(ok["duration_cv"], 0.45)

        bad = TwoActStoryArcSpec(
            primary_location_id="studio", act1_palette_hex=("#1B2A4A",), act2_palette_hex=("#1B2A4A",),
            pivot_blackout_shot_id="", reveal_shot_id="S03", recurring_props=("mug",),
            cast_voice_profiles=("v1",), target_lra_lu=4.0,
            shots=(
                {"shot_id": "S01", "act": 1, "location_id": "a", "cadence": "on-1s", "duration_s": 2.0, "props": ["mug"]},
                {"shot_id": "S02", "act": 1, "location_id": "b", "cadence": "on-1s", "duration_s": 2.0, "props": []},
                {"shot_id": "S03", "act": 2, "location_id": "c", "cadence": "on-1s", "duration_s": 2.0, "props": []},
            ),
            characters=({"hair_style": "short_bob"},),
        )
        br = audit_anime_story_demo_arc(bad)
        self.assertFalse(br["passed"])
        for code in (
            "audio_lra_too_flat", "two_act_palette_flip_missing", "insufficient_voice_profiles",
            "stage_teleporting_excess", "missing_act_pivot_blackout", "recurring_prop_missing_act",
            "reveal_beat_missing_or_short", "hold_share_out_of_band", "story_duration_cv_too_flat", "banned_short_bob_hair",
        ):
            self.assertIn(code, br["defects"], f"missing {code} in {br['defects']}")

        # Per-character override permits short hair cleanly.
        ovr = _clean_story_arc().to_dict()
        ovr["characters"] = [{"hair_style": "short_bob", "allow_short_override": True}]
        self.assertTrue(audit_anime_story_demo_arc(ovr)["passed"])

        pr = compile_anime_demo_shot_prompt(AnimeDemoShotSpec(
            "S01", "corner cafe window", "blinks toward steam cup", cadence="tome",
            hair_style="twintails", recurring_props=("coffee_mug",), multi_speaker_scene=True,
        ))
        self.assertTrue(pr["passed"], pr)
        self.assertIn("Jewel multi-layer eyes", pr["prompt"])
        self.assertIn("Natural touka specular bloom.", pr["prompt"])
        self.assertIn("Only the speaking character moves their lips.", pr["prompt"])
        self.assertIn("banned_short_bob_hair", compile_anime_demo_shot_prompt(AnimeDemoShotSpec("S02", "cafe", "nods", hair_style="short_bob"))["defects"])

        preset_p = REPO_ROOT / "presets" / "anime_story_demo_v1" / "preset.json"
        raw = preset_p.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
        self.assertEqual(VideoDesignCapsule.from_dict(data).capsule_id, "anime_story_demo_v1")
        self.assertEqual(data["composed_scene_calibration"]["min_flat_pct"], 62.0)
        self.assertEqual(data["story_arc_contract"]["hold_share_band"], [0.35, 0.75])
        qa = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(REPO_ROOT / "scripts" / "open_koma_qa.py"), "--preset", str(preset_p), "--apache-only", "--json"],
            cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(qa.returncode, 0, qa.stderr or qa.stdout)
        self.assertTrue(json.loads(qa.stdout, parse_constant=_reject_nonfinite)["passed"])

    def test_pillar_c_beat_fx_compositor_and_edl(self) -> None:
        import numpy as np

        fr = np.full((64, 64, 3), 40, dtype=np.uint8)
        fr[20:44, 24:40] = (220, 80, 120)
        inset = np.full((32, 32, 3), (240, 220, 90), dtype=np.uint8)
        spec = BeatFxShotSpec(
            "s1", "act2", 0.0, 0.25, "src1",
            punch_zoom=0.18, shake_px=4.0, rgb_split_px=3.0, bloom_flash=0.45,
            bloom_tint_rgb=(255, 220, 240), speed_ramp_start=0.5, speed_ramp_end=1.8,
            color_grade="neon", inset_box_norm=(0.05, 0.45, 0.55, 0.95), inset_border_px=2,
        )
        out = render_beat_fx_shot([fr, fr, fr, fr], spec, fps=60.0, inset_frames=[inset])
        self.assertEqual(out["output_frame_count"], 15)
        self.assertTrue(out["inset_applied"])
        self.assertTrue(all(x.dtype == np.uint8 and x.shape == (64, 64, 3) for x in out["frames"]))
        # Frame 0 is brighter from decaying bloom flash than final frame; inset border is dark (12).
        self.assertGreater(float(np.mean(out["frames"][0])), float(np.mean(out["frames"][-1])))
        self.assertLess(int(np.mean(out["frames"][0][3, 36:58])), 30)
        # Speed ramp produces monotonic indices.
        self.assertEqual(out["source_indices"], sorted(out["source_indices"]))

        # float32 [0,1] round-trip preserves dtype & range.
        out_f = render_beat_fx_shot([fr.astype(np.float32) / 255.0] * 4, BeatFxShotSpec("s2", "act1", 0.0, 0.1, "src2", punch_zoom=0.1), fps=60.0)
        self.assertTrue(all(x.dtype == np.float32 for x in out_f["frames"]))
        self.assertLessEqual(float(np.max(out_f["frames"][0])), 1.0)

        # Validation rejects bool / NaN / bad color_grade / bad inset box.
        with self.assertRaises(ValueError):
            BeatFxShotSpec("x", "a1", 0.0, 0.5, "c", punch_zoom=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BeatFxShotSpec("x", "a1", 0.0, 0.5, "c", bloom_flash=float("nan"))
        with self.assertRaises(ValueError):
            BeatFxShotSpec("x", "a1", 0.0, 0.5, "c", color_grade="cyberpunk")
        with self.assertRaises(ValueError):
            BeatFxShotSpec("x", "a1", 0.0, 0.5, "c", inset_box_norm=(0.5, 0.4, 0.0, 1.0))

        # EDL audit catches recycling, beat drift, WCAG flash violation, single act.
        bad_edl = [BeatFxShotSpec(f"s{i}", "a1", i * 0.2 + 0.12, 0.2, "loop", bloom_flash=0.5) for i in range(5)]
        be = audit_beat_fx_edl(bad_edl, bpm=120.0)
        for code in ("beat_fx_excess_shot_recycling", "beat_fx_grid_drift", "beat_fx_wcag_flash_violation", "beat_fx_single_act_flat"):
            self.assertIn(code, be["defects"], be)
        good_edl = [
            BeatFxShotSpec("s0", "a1", 0.0, 0.5, "c0", bloom_flash=0.5),
            BeatFxShotSpec("s1", "a1", 0.5, 0.5, "c1"),
            BeatFxShotSpec("s2", "a2", 1.0, 0.5, "c2", bloom_flash=0.5),
            BeatFxShotSpec("s3", "a2", 1.5, 0.5, "c3"),
        ]
        self.assertTrue(audit_beat_fx_edl(good_edl, bpm=120.0)["passed"])

    def test_review_p1_p2_regressions(self) -> None:
        import numpy as np

        # P1 #1: interleaved acts fail pivot ordering.
        inter = _clean_story_arc().to_dict()
        inter["shots"] = [
            {"shot_id": "S01", "act": 1, "location_id": "office_cubicle", "cadence": "tome", "duration_s": 1.2, "props": ["coffee_mug"]},
            {"shot_id": "S02", "act": 2, "location_id": "office_cubicle", "cadence": "on-1s", "duration_s": 0.9, "props": []},
            {"shot_id": "S03", "act": 1, "location_id": "office_cubicle", "cadence": "tome", "duration_s": 0.8, "is_blackout": True, "props": []},
            {"shot_id": "S04", "act": 2, "location_id": "office_cubicle", "cadence": "on-1s", "duration_s": 1.0, "props": ["coffee_mug"]},
            {"shot_id": "S05", "act": 2, "location_id": "office_cubicle", "cadence": "on-2s", "duration_s": 3.8, "props": ["coffee_mug"]},
        ]
        self.assertIn("missing_act_pivot_blackout", audit_anime_story_demo_arc(inter)["defects"])

        # P1 #2: snake_case bob tokens caught; "bobbing" allowed.
        for tok in ("pixie_cut", "wavy_bob", "short_bob_cut", "bob_cut"):
            r = compile_anime_demo_shot_prompt(AnimeDemoShotSpec("S1", "cafe", "turns", hair_style=tok))
            self.assertIn("banned_short_bob_hair", r["defects"], tok)
        ok_bobbing = compile_anime_demo_shot_prompt(AnimeDemoShotSpec("S2", "cafe", "head bobbing to rhythm", hair_style="twintails"))
        self.assertTrue(ok_bobbing["passed"], ok_bobbing)

        # P2 #10: strict min_cast_voices, cadence enum, is_blackout bool.
        with self.assertRaises(ValueError):
            audit_anime_story_demo_arc(_clean_story_arc(), min_cast_voices=True)  # type: ignore[arg-type]
        bad_cad = _clean_story_arc().to_dict()
        bad_cad["shots"][0]["cadence"] = "bogus_fps"
        with self.assertRaises(ValueError):
            audit_anime_story_demo_arc(bad_cad)
        bad_blk = _clean_story_arc().to_dict()
        bad_blk["shots"][0]["is_blackout"] = "yes"
        with self.assertRaises(ValueError):
            audit_anime_story_demo_arc(bad_blk)

        # P1 #3 & #4: duplicate ID, out-of-order/overlap, consecutive recycling ratio.
        dup_ov = [
            BeatFxShotSpec("s1", "a1", 0.5, 0.5, "c0"),
            BeatFxShotSpec("s1", "a2", 0.8, 0.5, "c0"),
        ]
        dr = audit_beat_fx_edl(dup_ov, bpm=120.0)
        self.assertIn("duplicate_shot_id", dr["defects"])
        self.assertIn("edl_out_of_order_or_overlap", dr["defects"])
        self.assertAlmostEqual(dr["recycle_ratio"], 0.5, places=4)
        adj_rec = [
            BeatFxShotSpec(f"s{i}", "a1" if i < 3 else "a2", i * 0.5, 0.5, src)
            for i, src in enumerate(("A", "A", "B", "B", "C", "C"))
        ]
        ar = audit_beat_fx_edl(adj_rec, bpm=120.0)
        self.assertAlmostEqual(ar["recycle_ratio"], 0.5, places=4)
        self.assertIn("beat_fx_excess_shot_recycling", ar["defects"])

        # P1 #5: exact legal 3.0 Hz flash cadence passes.
        legal_3hz = [BeatFxShotSpec(f"f{i}", "a1" if i < 3 else "a2", i / 3.0, 1.0 / 3.0, f"c{i}", bloom_flash=0.5) for i in range(6)]
        lr = audit_beat_fx_edl(legal_3hz, bpm=180.0, wcag_max_flashes_per_s=3.0)
        self.assertEqual(lr["max_flashes_per_1s"], 3, lr)
        self.assertNotIn("beat_fx_wcag_flash_violation", lr["defects"])

        # P2 #11: tiny inset box that doesn't draw reports inset_applied=False; bad mapping kwarg raises ValueError.
        fr = np.full((16, 16, 3), 80, dtype=np.uint8)
        tiny = render_beat_fx_shot([fr], BeatFxShotSpec("t", "a1", 0.0, 0.1, "c", inset_box_norm=(0.0, 0.05, 0.0, 0.05)), fps=24.0, inset_frames=[fr])
        self.assertFalse(tiny["inset_applied"])
        with self.assertRaises(ValueError):
            audit_beat_fx_edl([{"bogus": 1}], bpm=120.0)

        # P1 #6 & #7: halo_warn_ratio=None with max_halo_excess_ratio=0.10 succeeds; 8x8 frames don't crash DIS.
        f8 = [np.full((8, 8, 3), 120, dtype=np.uint8), np.full((8, 8, 3), 120, dtype=np.uint8)]
        self.assertTrue(audit_cel_block_cleanliness(f8, max_halo_excess_ratio=0.10)["passed"])
        self.assertEqual(purify_cel_sequence(f8)["frame_count"], 2)
        with self.assertRaises(ValueError):
            audit_cel_block_cleanliness(f8, halo_warn_ratio=0.20, max_halo_excess_ratio=0.10)

        # P1 #8 & P2 #9: strict subject_mask, frame_rgb NaN with mask, min_area_frac=0.0 empty mask, lighting thresholds.
        scene = [np.full((16, 16, 3), 120, dtype=np.uint8) for _ in range(8)]
        for bad_m in ("bad", np.zeros((16, 16), dtype=np.complex64), np.zeros((16, 16, 0), dtype=np.uint8), np.full((16, 16), float("nan"), dtype=np.float32)):
            with self.assertRaises(ValueError):
                audit_anime_motion_fluidity(scene, subject_mask=bad_m)
            with self.assertRaises(ValueError):
                audit_centered_portrait_bbox(scene[0], subject_mask=bad_m)
        nan_fr = np.full((16, 16, 3), float("nan"), dtype=np.float32)
        with self.assertRaises(ValueError):
            audit_centered_portrait_bbox(nan_fr, subject_mask=np.ones((16, 16), dtype=np.uint8))
        empty_bb = audit_centered_portrait_bbox(scene[0], subject_mask=np.zeros((16, 16), dtype=np.uint8), min_area_frac=0.0)
        self.assertFalse(empty_bb["bbox_detected"])
        for kw in ({"max_hsv_sat_p90": True}, {"min_flat_pct": float("nan")}, {"max_r3_over_r1": float("inf")}, {"dark_val_mask_thresh": -0.1}, {"normalize_flat_scale_h": True}):
            with self.assertRaises(ValueError):
                audit_cel_saturation_and_cleanliness(scene[0], **kw)  # type: ignore[arg-type]

    def test_zero_heavy_top_level_imports(self) -> None:
        code = (
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.v3.design.anime_story_demo; "
            "import koma_h3.v3.satsuei.beat_fx_compositor_v3; "
            "banned = ('numpy', 'cv2', 'scipy', 'torch', 'PIL', 'onnxruntime'); "
            "bad = [m for m in banned if m in sys.modules]; "
            "assert not bad, bad"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
