# SPDX-License-Identifier: Apache-2.0
"""Phase 7 tests: cel_purify_v3, anime_acting_and_staging, preset, and zero heavy top-level imports."""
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

from koma_h3.v3.design.anime_acting_and_staging import (
    LongHairCharacterArchetype,
    audit_anime_motion_fluidity,
    compile_sakuga_acting_and_hair_prompt,
    retime_to_anime_spacing_chart,
)
from koma_h3.v3.design.capsule_recipe import VideoDesignCapsule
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


class TestPhase7CelPurifyAndAnimeMotion(unittest.TestCase):
    def test_cel_purify_config_and_input_validation(self) -> None:
        cfg = CelPurifyConfig()
        d = cfg.to_dict()
        self.assertEqual(d["flat_mode"], "rgf")
        self.assertAlmostEqual(d["awarp_chroma_depth"] / d["awarp_luma_depth"], 2.75, places=2)
        with self.assertRaises(ValueError):
            CelPurifyConfig(flat_mode="kuwahara")
        with self.assertRaises(ValueError):
            CelPurifyConfig(rgf_sigma_color=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CelPurifyConfig(awarp_luma_depth=float("nan"))
        with self.assertRaises(ValueError):
            CelPurifyConfig(shock_dt=-0.1)

        import numpy as np
        with self.assertRaises(ValueError):
            purify_cel_frame(np.zeros((16, 16, 3), dtype=bool))
        with self.assertRaises(ValueError):
            purify_cel_frame(np.full((16, 16, 3), float("inf"), dtype=np.float32))
        with self.assertRaises(ValueError):
            purify_cel_frame(np.zeros((4, 4, 3), dtype=np.uint8))

    def test_cel_purify_flatting_edge_tightening_eye_and_cut_reset(self) -> None:
        import cv2
        import numpy as np

        rng = np.random.default_rng(123)
        base = np.full((96, 96, 3), (205, 195, 185), dtype=np.uint8)
        base[24:72, 24:72] = (55, 72, 130)
        # Eye-like bright catchlight inside dark pupil box.
        base[38:52, 38:52] = (20, 22, 28)
        base[42:45, 42:45] = (250, 250, 252)
        fuzzy = cv2.GaussianBlur(base, (0, 0), 1.6)
        noisy = np.clip(fuzzy.astype(np.int16) + rng.integers(-5, 6, size=base.shape), 0, 255).astype(np.uint8)

        raw_m = audit_cel_block_cleanliness([noisy])
        pur_u8 = purify_cel_frame(noisy)
        self.assertEqual(pur_u8.dtype, np.uint8)
        self.assertEqual(pur_u8.shape, noisy.shape)
        pur_m = audit_cel_block_cleanliness([pur_u8])
        self.assertLess(pur_m["flat_std_255"], raw_m["flat_std_255"])
        self.assertLess(pur_m["edge_10_90_px"], raw_m["edge_10_90_px"])
        # Catchlight pixel is protected bit-for-bit near raw input value.
        self.assertLess(abs(float(np.mean(pur_u8[42:45, 42:45])) - float(np.mean(noisy[42:45, 42:45]))), 2.0)
        # Unblurred sharp catchlight stays > 240 after purification.
        pur_sharp = purify_cel_frame(base)
        self.assertGreater(float(np.mean(pur_sharp[42:45, 42:45])), 240.0)

        # float32 [0,1] round-trip preserves dtype & range.
        unit = noisy.astype(np.float32) / 255.0
        pur_f = purify_cel_frame(unit)
        self.assertEqual(pur_f.dtype, np.float32)
        self.assertGreaterEqual(float(np.min(pur_f)), 0.0)
        self.assertLessEqual(float(np.max(pur_f)), 1.0)

        # Bilateral fallback path works cleanly without ximgproc.
        bil = purify_cel_frame(noisy, CelPurifyConfig(flat_mode="bilateral", chroma_guided_align=False))
        self.assertEqual(bil.shape, noisy.shape)

        # Sequence cut reset triggers on sharp scene change + passthrough resets cleanly.
        scene_b = np.full((96, 96, 3), (30, 140, 210), dtype=np.uint8)
        seq = purify_cel_sequence([noisy, noisy, scene_b, scene_b], passthrough_indices=(0,))
        self.assertEqual(seq["frame_count"], 4)
        self.assertIn(2, seq["cut_reset_indices"])
        self.assertTrue(np.array_equal(seq["frames"][0], noisy))

        # Cleanliness auditor catches pure black & fuzzy noise.
        blk = np.zeros((32, 32, 3), dtype=np.uint8)
        self.assertIn("cel_pure_black_excess", audit_cel_block_cleanliness([blk])["defects"])
        self.assertFalse(raw_m["passed"])

    def test_spacing_chart_retiming_cut_lock_and_laplacian_pick(self) -> None:
        import cv2
        import numpy as np

        shot_a: list[Any] = []
        for i in range(6):
            fr = np.full((96, 96, 3), 200, dtype=np.uint8)
            fr[24:72, 10 + i * 2:24 + i * 2] = (40, 50, 90)
            # Make odd frames intentionally blurrier so Laplacian pick prefers sharp frames.
            shot_a.append(cv2.GaussianBlur(fr, (0, 0), 1.8) if i % 2 == 1 else fr)
        shot_b: list[Any] = []
        for i in range(6):
            fr = np.full((96, 96, 3), 35, dtype=np.uint8)
            fr[20:76, 14 + i * 2:28 + i * 2] = (230, 200, 150)
            shot_b.append(fr)

        res = retime_to_anime_spacing_chart(shot_a + shot_b, target_len=12, use_laplacian_pick=True)
        self.assertEqual(res["output_frame_count"], 12)
        self.assertEqual(res["cut_count"], 1)
        self.assertEqual(res["shot_boundaries"], [0, 6, 12])
        self.assertGreater(res["overshoot_peak"], 1.0)
        self.assertEqual(len(res["frames"]), 12)
        # Ensure frames from shot A stay before cut and shot B after cut.
        self.assertTrue(all(idx < 6 for idx in res["source_indices"][:6]))
        self.assertTrue(all(idx >= 6 for idx in res["source_indices"][6:]))

        with self.assertRaises(ValueError):
            retime_to_anime_spacing_chart(shot_a, overshoot_amp=0.25)
        with self.assertRaises(ValueError):
            retime_to_anime_spacing_chart(shot_a, damping=0.1)
        with self.assertRaises(ValueError):
            retime_to_anime_spacing_chart(shot_a, curve="bounce")
        with self.assertRaises(ValueError):
            retime_to_anime_spacing_chart(shot_a, overshoot_amp=True)  # type: ignore[arg-type]

    def test_anime_motion_fluidity_and_hair_lag(self) -> None:
        import numpy as np

        # Centered uniform linear motion (monotonic, no wrap spike) -> fails kurtosis + symmetry.
        bad: list[Any] = []
        for t in range(16):
            fr = np.full((64, 64, 3), 210, dtype=np.uint8)
            fr[16:48, 22:42] = np.uint8(80 + t * 5)
            bad.append(fr)
        br = audit_anime_motion_fluidity(bad, strict_border_sym=True)
        self.assertFalse(br["passed"])
        self.assertIn("linear_jelly_stiff_motion", br["defects"])
        self.assertIn("dead_center_frontal_twinning", br["defects"])

        # Synthetic torso pulse at t=4 followed by hair pulse at t=7 (lag = 3f).
        seq: list[Any] = []
        for t in range(18):
            fr = np.full((64, 64, 3), 205, dtype=np.uint8)
            ty = 34 if t == 4 else (32 if t == 5 else 30)
            hy = 14 if t == 7 else (12 if t == 8 else 10)
            fr[ty:ty + 20, 8:24] = (45, 55, 95)
            fr[hy:hy + 12, 28:46] = (180, 90, 60)
            seq.append(fr)
        ok_lag = audit_anime_motion_fluidity(
            seq, hair_roi=(4, 30, 26, 52), torso_roi=(26, 60, 4, 26), min_hair_lag_frames=2, max_hair_lag_frames=6,
        )
        self.assertEqual(ok_lag["hair_lag_frames"], 3, ok_lag)
        self.assertNotIn("hair_followthrough_missing_lag", ok_lag["defects"])

        # Same-frame synchronous pulse (lag=0) fails hair followthrough lag check.
        bad_lag: list[Any] = []
        for t in range(18):
            fr = np.full((64, 64, 3), 205, dtype=np.uint8)
            dy = 4 if t == 4 else 0
            fr[30 + dy:50 + dy, 8:24] = (45, 55, 95)
            fr[10 + dy:22 + dy, 28:46] = (180, 90, 60)
            bad_lag.append(fr)
        bl = audit_anime_motion_fluidity(
            bad_lag, hair_roi=(4, 30, 26, 52), torso_roi=(26, 60, 4, 26), min_hair_lag_frames=2, max_hair_lag_frames=6,
        )
        self.assertIn("hair_followthrough_missing_lag", bl["defects"])

    def test_longhair_prompt_compiler_and_preset(self) -> None:
        ok = compile_sakuga_acting_and_hair_prompt(
            LongHairCharacterArchetype("hero", "waist_straight", k_segments=7, k_ratio=0.65, damping_zeta=0.48),
            action_beat="whips head toward doorway lantern",
            yaw_deg=30.0, counter_tilt_deg=11.0, foreground_occluder="wooden doorframe", dialogue_line="Wait.",
        )
        self.assertTrue(ok["passed"], ok)
        self.assertEqual(ok["joint_break_order"], ["eyes", "head", "shoulders", "torso"])
        self.assertEqual(ok["spacing_phases"], ["anticipation", "burst", "overshoot", "settle"])
        self.assertIn("on-2s", ok["prompt"])
        self.assertIn("on-1s_burst", ok["prompt"])

        for bad_style in ("short_bob", "bob", "pixie", "short"):
            r = compile_sakuga_acting_and_hair_prompt(
                LongHairCharacterArchetype("bad", bad_style), action_beat="nods", yaw_deg=0.0, counter_tilt_deg=0.0,
            )
            self.assertFalse(r["passed"], bad_style)
            self.assertIn("banned_short_bob_hair", r["defects"])
            self.assertIn("flat_frontal_camera_angle", r["defects"])
            self.assertIn("missing_counter_tilt_staging", r["defects"])

        preset_p = REPO_ROOT / "presets" / "sakuga_longhair_cel_v1" / "preset.json"
        raw = preset_p.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
        self.assertEqual(VideoDesignCapsule.from_dict(data).capsule_id, "sakuga_longhair_cel_v1")
        self.assertEqual(data["hair_policy"], "long_styled_only")
        self.assertTrue(data["forbid_short_bob"])
        self.assertEqual(data["anim2d_v1_opt_in_note"]["trigger_prefix"], "Anim2D, ")
        self.assertTrue(data["anim2d_v1_opt_in_note"]["bypass_lora_required"])
        qa = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(REPO_ROOT / "scripts" / "open_koma_qa.py"), "--preset", str(preset_p), "--apache-only", "--json"],
            cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(qa.returncode, 0, qa.stderr or qa.stdout)
        self.assertTrue(json.loads(qa.stdout, parse_constant=_reject_nonfinite)["passed"])

    def test_review_p1_p2_regressions(self) -> None:
        import cv2
        import numpy as np

        # P1 #1: Pearson hair-lag strictly bounded in [-1, 1]; negative leading hair lag fails.
        lead_seq: list[Any] = []
        for t in range(18):
            fr = np.full((64, 64, 3), 205, dtype=np.uint8)
            hy = 14 if t == 4 else (12 if t == 5 else 10)
            ty = 34 if t == 7 else (32 if t == 8 else 30)
            fr[ty:ty + 20, 8:24] = (45, 55, 95)
            fr[hy:hy + 12, 28:46] = (180, 90, 60)
            lead_seq.append(fr)
        lr = audit_anime_motion_fluidity(
            lead_seq, hair_roi=(4, 30, 26, 52), torso_roi=(26, 60, 4, 26), min_hair_lag_frames=2, max_hair_lag_frames=6,
        )
        self.assertLessEqual(abs(lr["hair_lag_corr"]), 1.0)
        self.assertEqual(lr["hair_lag_frames"], -3, lr)
        self.assertIn("hair_followthrough_missing_lag", lr["defects"])

        rng = np.random.default_rng(99)
        uncorr = [np.clip(rng.integers(0, 255, size=(64, 64, 3)), 0, 255).astype(np.uint8) for _ in range(18)]
        ur = audit_anime_motion_fluidity(uncorr, hair_roi=(4, 28, 28, 56), torso_roi=(32, 60, 4, 28))
        self.assertLessEqual(abs(ur["hair_lag_corr"]), 1.0)

        # P1 #2: monotonic Sobel 0.125 edge width across sigma 0.5 < 1.5 < 2.5.
        base = np.full((96, 96, 3), 200, dtype=np.uint8)
        base[24:72, 24:72] = (50, 60, 90)
        ews = [audit_cel_block_cleanliness([cv2.GaussianBlur(base, (0, 0), s)])["edge_10_90_px"] for s in (0.5, 1.5, 2.5)]
        self.assertLess(ews[0], ews[1], ews)
        self.assertLess(ews[1], ews[2], ews)
        self.assertLess(ews[0], 2.3, ews)

        # P1 #3: reject complex, uint16, mixed dtypes; consistent float32 sequence output.
        for bad_dt in (np.complex64, np.uint16, np.int32):
            with self.assertRaises(ValueError):
                purify_cel_frame(np.zeros((16, 16, 3), dtype=bad_dt))
            with self.assertRaises(ValueError):
                audit_anime_motion_fluidity([np.zeros((16, 16, 3), dtype=bad_dt)] * 6)
        f_small = np.full((16, 16, 3), 0.2, dtype=np.float32)
        f_hi = np.full((16, 16, 3), 0.8, dtype=np.float32)
        seq_f = purify_cel_sequence([f_small, f_hi])
        self.assertTrue(all(fr.dtype == np.float32 for fr in seq_f["frames"]))
        with self.assertRaises(ValueError):
            purify_cel_sequence([np.zeros((16, 16, 3), dtype=np.uint8), f_small])

        # P1 #4: target_len < detected shot count raises ValueError.
        sa = np.full((48, 48, 3), 200, dtype=np.uint8)
        sb = np.full((48, 48, 3), 30, dtype=np.uint8)
        with self.assertRaises(ValueError):
            retime_to_anime_spacing_chart([sa, sa, sa, sb, sb, sb], target_len=1)

        # P2 #5: 4D ndarray sequence, passthrough bounds, shape-mismatch reset, l0_rgf path.
        arr4 = np.stack([base, base], axis=0)
        res4 = purify_cel_sequence(arr4, CelPurifyConfig(flat_mode="l0_rgf"))
        self.assertEqual(res4["frame_count"], 2)
        with self.assertRaises(ValueError):
            purify_cel_sequence(arr4, passthrough_indices=(5,))
        with self.assertRaises(ValueError):
            purify_cel_sequence(arr4, passthrough_indices=(True,))  # type: ignore[arg-type]
        small_b = np.full((64, 64, 3), 180, dtype=np.uint8)
        res_sh = purify_cel_sequence([base, small_b])
        self.assertIn(1, res_sh["cut_reset_indices"])

        # P2 #6: accel_contrast jitter immunity, signed yaw -28 deg, bob in action_beat, extended ban tokens, archetype validation.
        jit: list[Any] = []
        for t in range(16):
            fr = np.full((64, 64, 3), 210, dtype=np.uint8)
            fr[16:48, 22:42] = np.uint8(80 + t * 5 + (1 if t == 8 else 0))
            jit.append(fr)
        jr = audit_anime_motion_fluidity(jit)
        self.assertIn("linear_jelly_stiff_motion", jr["defects"], jr)
        ok_left = compile_sakuga_acting_and_hair_prompt(
            LongHairCharacterArchetype("l", "ponytail_long"), action_beat="turns left", yaw_deg=-28.0, counter_tilt_deg=11.0,
        )
        self.assertTrue(ok_left["passed"], ok_left)
        beat_bob = compile_sakuga_acting_and_hair_prompt(
            LongHairCharacterArchetype("ok", "waist_straight"), action_beat="her short bob flips in wind", yaw_deg=28.0, counter_tilt_deg=11.0,
        )
        self.assertIn("banned_short_bob_hair", beat_bob["defects"])
        for bs in ("pageboy", "crew cut", "tomboy crop"):
            self.assertIn("banned_short_bob_hair", compile_sakuga_acting_and_hair_prompt(LongHairCharacterArchetype("b", bs), action_beat="turns")["defects"])
        with self.assertRaises(ValueError):
            LongHairCharacterArchetype("", "twintails")
        with self.assertRaises(ValueError):
            LongHairCharacterArchetype("x", "twintails", k_segments=2)
        # 2-frame hard cut clip detected via absolute min_cut_diff.
        r2 = retime_to_anime_spacing_chart([sa, sb], target_len=2, min_cut_diff=35.0)
        self.assertEqual(r2["cut_count"], 1)

    def test_zero_heavy_top_level_imports(self) -> None:
        code = (
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.v3.satsuei.cel_purify_v3; "
            "import koma_h3.v3.design.anime_acting_and_staging; "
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
