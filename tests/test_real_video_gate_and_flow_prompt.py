# SPDX-License-Identifier: Apache-2.0
"""Adversarial tests for real-video provenance/motion gates and anti-stiffness prompt compiler."""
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
    audit_non_affine_interior_motion,
    audit_video_provenance,
    compile_anti_stiffness_video_prompt,
    evaluate_whole_film_release,
)
from koma_h3.v3.ir.capabilities import (
    ENGINE_CAPABILITY_REGISTRY,
    assert_backend_allowed,
    resolve_allowed_backends,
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


def _sharp_cel_plate(np: object, h: int = 180, w: int = 240) -> object:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)  # type: ignore[attr-defined]
    img = np.stack([  # type: ignore[attr-defined]
        42.0 + 38.0 * (yy / h) + 18.0 * np.sin(xx * 18.0 / w) * np.cos(yy * 11.0 / h),  # type: ignore[attr-defined]
        54.0 + 30.0 * (xx / w) + 20.0 * np.cos(xx * 14.0 / w + yy * 8.0 / h),  # type: ignore[attr-defined]
        76.0 + 44.0 * (1.0 - yy / h) + 16.0 * np.sin(yy * 18.0 / h),  # type: ignore[attr-defined]
    ], axis=-1)
    for k in range(1, 6):
        x0 = int(k * w / 6)
        img[:, x0 : x0 + 2] = [20.0, 24.0, 38.0]
        img[int(h * 0.22) : int(h * 0.44), x0 + 6 : x0 + 18] = [184.0, 152.0, 114.0]
    for frac in (0.2, 0.5, 0.8):
        img[int(frac * h) : int(frac * h) + 2, :] = [18.0, 22.0, 34.0]
    return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)  # type: ignore[attr-defined]


class TestRealVideoGateAndFlowPrompt(unittest.TestCase):
    def test_zero_heavy_imports_in_clean_subprocess(self) -> None:
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.v3.qa.real_video_gate; "
            "import koma_h3.v3; "
            "banned = ('numpy', 'torch', 'cv2', 'PIL', 'scipy', 'diffusers', 'transformers'); "
            "leaked = [m for m in banned if m in sys.modules]; "
            "assert not leaked, f'leaked={leaked}'; "
            "print('CLEAN_REAL_VIDEO_GATE_IMPORTS')"
        )
        proc = _run_py("-c", probe)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("CLEAN_REAL_VIDEO_GATE_IMPORTS", proc.stdout)

    def test_provenance_rejects_pillow_affine_slideshow_and_non_diffusion(self) -> None:
        slideshow = [
            {"shot_id": f"S{i:02d}", "render_source": "pillow_affine", "backend_id": "pillow", "used_fallback": True}
            for i in range(1, 12)
        ]
        rep = audit_video_provenance(slideshow, deliverable_kind="final_video", min_real_video_ratio=1.0)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["shot_count"], 11)
        self.assertEqual(rep["real_video_count"], 0)
        self.assertEqual(rep["used_fallback_count"], 11)
        self.assertEqual(rep["real_video_ratio"], 0.0)
        self.assertTrue(rep["is_final_video"])
        self.assertIn("fake_video_fallback_forbidden", rep["defects"])
        self.assertIn("real_video_ratio_below_threshold", rep["defects"])

        unk = [{"shot_id": "S01", "render_source": "video_diffusion", "backend_id": "unknown_backend"}]
        rep_unk = audit_video_provenance(unk)
        self.assertFalse(rep_unk["passed"])
        self.assertIn("non_diffusion_backend_in_final_video", rep_unk["defects"])
        self.assertIn("real_video_ratio_below_threshold", rep_unk["defects"])

        ok_manifest = [
            {"shot_id": "S01", "render_source": "video_diffusion", "backend_id": "google_flow_veo", "used_fallback": False},
            {"shot_id": "S02", "render_source": "video_diffusion", "backend_id": "framepack_local", "used_fallback": False},
            {"shot_id": "S03", "render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b"},
        ]
        ok_rep = audit_video_provenance(ok_manifest)
        self.assertTrue(ok_rep["passed"])
        self.assertEqual(ok_rep["real_video_ratio"], 1.0)

    def test_animatic_deliverable_filename_policy_and_strict_used_fallback(self) -> None:
        draft_manifest = [{"shot_id": "S01", "render_source": "animatic_draft", "backend_id": "pillow"}]
        for ok_name in ("ep01_animatic_v1.mp4", "ep01_draft.mp4", "draft-cut.mp4", "animatic.mp4"):
            res = audit_video_provenance(draft_manifest, deliverable_kind="animatic", output_name=ok_name)
            self.assertTrue(res["passed"], f"{ok_name}: {res}")
            self.assertFalse(res["is_final_video"])

        for bad_name in ("", "final_1080p.mp4", "overdraft_final_1080p.mp4", "drafts/final_1080p.mp4", r"drafts\final_1080p.mp4"):
            res = audit_video_provenance(draft_manifest, deliverable_kind="animatic", output_name=bad_name)
            self.assertFalse(res["passed"], f"{bad_name}: {res}")
            self.assertIn("animatic_misleading_filename", res["defects"])

        with self.assertRaises(ValueError):
            audit_video_provenance([])
        with self.assertRaises(ValueError):
            audit_video_provenance([{"render_source": "video_diffusion"}], deliverable_kind="preview")
        with self.assertRaises(ValueError):
            audit_video_provenance([{"render_source": "video_diffusion"}], min_real_video_ratio=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_video_provenance([{"render_source": "video_diffusion"}], min_real_video_ratio=float("nan"))
        for bad_fb in (None, "yes", 1, 0):
            with self.assertRaises(ValueError, msg=f"used_fallback={bad_fb!r}"):
                audit_video_provenance([{"render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b", "used_fallback": bad_fb}])

    def test_adversarial_pillow_zoom_rotation_shear_grain_and_fade(self) -> None:
        import numpy as np
        from PIL import Image

        t_len, h, w = 16, 180, 240
        base = _sharp_cel_plate(np, h=h, w=w)
        pil_base = Image.fromarray(base)

        # 1) PIL.Image.resize(BICUBIC / BILINEAR / NEAREST).crop() sharp-ink cel zoom.
        for rname, rmode in (("BICUBIC", Image.BICUBIC), ("BILINEAR", Image.BILINEAR), ("NEAREST", Image.NEAREST)):
            zoom_frames = []
            for t in range(t_len):
                sc = 1.0 + 0.015 * t
                nw, nh = int(round(w * sc)), int(round(h * sc))
                big = pil_base.resize((nw, nh), resample=rmode)
                ox, oy = (nw - w) // 2, (nh - h) // 2
                zoom_frames.append(np.asarray(big.crop((ox, oy, ox + w, oy + h))))
            rep = audit_non_affine_interior_motion(np.stack(zoom_frames), fps=24.0)
            self.assertFalse(rep["passed"], f"{rname}: {rep}")
            self.assertIn("affine_slideshow_detected", rep["defects"], f"{rname}: {rep}")

        # 2) Rotations (0.5 deg/f and 1.5 deg/f) and shear.
        for deg_f in (0.5, 1.5):
            rot = np.stack([np.asarray(pil_base.rotate(deg_f * t, resample=Image.BICUBIC)) for t in range(t_len)])
            rep = audit_non_affine_interior_motion(rot, fps=24.0)
            self.assertFalse(rep["passed"], f"rot={deg_f}: {rep}")
            self.assertIn("affine_slideshow_detected", rep["defects"], f"rot={deg_f}: {rep}")

        shear = np.stack([
            np.asarray(pil_base.transform((w, h), Image.AFFINE, (1.0, 0.015 * t, -0.015 * t * h / 2.0, 0.0, 1.0, 0.0), resample=Image.BICUBIC))
            for t in range(t_len)
        ])
        shear_rep = audit_non_affine_interior_motion(shear, fps=24.0)
        self.assertFalse(shear_rep["passed"], shear_rep)
        self.assertIn("affine_slideshow_detected", shear_rep["defects"], shear_rep)

        # 3) Static grain sigma=14 must fail as stiff/static (zero false pass!).
        rng = np.random.default_rng(42)
        grain = np.clip(base[None, ...].astype(np.float64) + rng.normal(0.0, 14.0, (t_len, h, w, 3)), 0.0, 255.0).astype(np.uint8)
        grain_rep = audit_non_affine_interior_motion(grain, fps=24.0)
        self.assertFalse(grain_rep["passed"], grain_rep)
        self.assertIn("stiff_mannequin_low_nonrigid_motion", grain_rep["defects"], grain_rep)

        # 4) Uniform fade must fail as stiff (NOT affine_slideshow_detected).
        fade = np.stack([np.full((h, w, 3), int(min(255, t * 14)), dtype=np.uint8) for t in range(t_len)])
        fade_rep = audit_non_affine_interior_motion(fade, fps=24.0)
        self.assertFalse(fade_rep["passed"], fade_rep)
        self.assertIn("stiff_mannequin_low_nonrigid_motion", fade_rep["defects"], fade_rep)
        self.assertNotIn("affine_slideshow_detected", fade_rep["defects"])

        # 5) Stiff mannequin + intentional ma/tome bypass + constant flat frame.
        stiff = np.repeat(base[None, ...], t_len, axis=0)
        for t in range(t_len):
            stiff[t, 76:82, 114:126] = [212 if t % 2 == 0 else 196, 104, 112]
        stiff_rep = audit_non_affine_interior_motion(stiff, fps=24.0)
        self.assertFalse(stiff_rep["passed"], stiff_rep)
        self.assertIn("stiff_mannequin_low_nonrigid_motion", stiff_rep["defects"])
        self.assertTrue(audit_non_affine_interior_motion(stiff, intentional_ma_tome=True)["passed"])

        flat = np.full((8, 32, 32, 3), 80, dtype=np.uint8)
        flat_rep = audit_non_affine_interior_motion(flat)
        self.assertFalse(flat_rep["passed"])
        self.assertIn("stiff_mannequin_low_nonrigid_motion", flat_rep["defects"])
        self.assertGreater(flat_rep["fit_failures"], 0)

        # 6) Subtle real 2D cel animation (blink + 1.5px breathing + gentle hair sway) -> PASS.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        subtle = []
        for t in range(t_len):
            ph = 2.0 * math.pi * t / float(t_len)
            fr = base.copy().astype(np.float64)
            by = 1.5 * math.sin(ph)
            body = (np.abs(xx - w / 2.0) < w * 0.18) & (yy >= h * 0.48 + by) & (yy < h)
            fr[body] = [56.0, 72.0, 118.0]
            head = ((xx - w / 2.0) ** 2 / (w * 0.13) ** 2 + (yy - (h * 0.32 + by)) ** 2 / (h * 0.18) ** 2) < 1.0
            fr[head] = [235.0, 205.0, 185.0]
            sw = 6.0 * math.sin(ph)
            hl = (xx > w * 0.32 + sw) & (xx < w * 0.40 + sw) & (yy > h * 0.18) & (yy < h * 0.66)
            hr = (xx > w * 0.60 + sw) & (xx < w * 0.68 + sw) & (yy > h * 0.18) & (yy < h * 0.66)
            fr[hl | hr] = [38.0, 30.0, 56.0]
            if 5 <= t <= 7:
                fr[int(h * 0.29 + by) : int(h * 0.33 + by), int(w * 0.43) : int(w * 0.57)] = [235.0, 205.0, 185.0]
            else:
                fr[int(h * 0.29 + by) : int(h * 0.33 + by), int(w * 0.43) : int(w * 0.47)] = [28.0, 32.0, 50.0]
                fr[int(h * 0.29 + by) : int(h * 0.33 + by), int(w * 0.53) : int(w * 0.57)] = [28.0, 32.0, 50.0]
            subtle.append(np.clip(fr, 0.0, 255.0).astype(np.uint8))
        sub_rep = audit_non_affine_interior_motion(np.stack(subtle), fps=24.0)
        self.assertTrue(sub_rep["passed"], sub_rep)

        # 7) Full deforming normalized [0, 1] float -> PASS; assume_255=True keeps scale raw.
        deform = np.repeat(base[None, ...].astype(np.float64), t_len, axis=0)
        for t in range(t_len):
            ph = 2.0 * math.pi * t / float(t_len)
            cx_c = w / 2.0 + 16.0 * math.sin(ph)
            torso = (np.abs(xx - cx_c - 0.18 * (yy - h * 0.55) * math.sin(ph)) < h * 0.12) & (yy > h * 0.32) & (yy < h * 0.88)
            deform[t][torso] = [190.0, 88.0, 92.0]
            ax = cx_c + 34.0 * math.cos(ph * 1.5 - 0.4)
            ay = h * 0.5 + 24.0 * math.sin(ph * 1.5 - 0.4)
            arm = ((xx - ax) ** 2 + (yy - ay) ** 2) < (h * 0.09) ** 2
            deform[t][arm] = [225.0, 194.0, 152.0]
            rib_y = h * 0.33 + h * 0.11 * np.sin(xx * 0.08 - ph * 2.0)
            rib = (xx > w * 0.15) & (xx < w * 0.85) & (np.abs(yy - rib_y) < h * 0.045)
            deform[t][rib] = [232.0, 178.0, 82.0]
        ok_rep = audit_non_affine_interior_motion((deform / 255.0).astype(np.float32), fps=24.0)
        self.assertTrue(ok_rep["passed"], ok_rep)
        dark_raw = audit_non_affine_interior_motion((deform / 255.0).astype(np.float32), assume_255=True)
        self.assertFalse(dark_raw["passed"])

        # 8) Reject NaN / bool / short sequences.
        bad_nan = flat.astype(np.float32)
        bad_nan[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            audit_non_affine_interior_motion(bad_nan)
        with self.assertRaises(ValueError):
            audit_non_affine_interior_motion(np.zeros((8, 32, 32, 3), dtype=bool))
        with self.assertRaises(ValueError):
            audit_non_affine_interior_motion(np.zeros((4, 32, 32, 3), dtype=np.uint8))

    def test_compile_anti_stiffness_prompt_negation_and_false_hits(self) -> None:
        # Cut-out (hyphenated) without negation MUST reject; google_flow_veo_fast > 6s MUST reject.
        bad_cut = compile_anti_stiffness_video_prompt(
            style_clause="cel-shaded anime",
            subject_clause="courier with cut-out layers",
            action_physics="no weight shift, never leans or pivots, does not sway",
            camera_behavior="slow push",
            lighting_clause="cool twilight key",
            backend_id="google_flow_veo_fast",
            max_clip_s=8.0,
        )
        self.assertFalse(bad_cut["passed"])
        self.assertIn("forbidden_cutout_compositing_language", bad_cut["defects"])
        self.assertIn("static_pose_stiffness_risk", bad_cut["defects"])
        self.assertIn("veo_clip_too_long_stiffness_risk", bad_cut["defects"])
        self.assertEqual(bad_cut["momentum_hits"], [])

        # ZH negated momentum + ambiguous false-hit phrases MUST reject.
        for bad_act in (
            "静止不动，无转身，不要摆动",
            "手冲咖啡看弹幕",
            "relaxing in a hot spring with a dash of salt",
        ):
            r = compile_anti_stiffness_video_prompt(
                style_clause="2D cel anime",
                subject_clause="traveler",
                action_physics=bad_act,
                camera_behavior="locked shot",
                lighting_clause="warm dusk key",
                backend_id="wan22_ti2v_5b",
            )
            self.assertFalse(r["passed"], f"{bad_act}: {r}")
            self.assertIn("static_pose_stiffness_risk", r["defects"], f"{bad_act}: {r}")

        # Explicit negation banning cutouts MUST NOT false-trigger!
        ban_cutout_ok = compile_anti_stiffness_video_prompt(
            style_clause="手绘赛璐璐动画",
            subject_clause="雨夜骑手，不要贴纸，不用抠图",
            action_physics="重心前倾转身，风衣下摆剧烈甩动并飘起回弹",
            camera_behavior="do not use cutout, no sticker overlay, not an empty background",
            lighting_clause="side streetlight key",
            backend_id="google_flow_veo",
            lock_camera=True,
            max_clip_s=5.0,
        )
        self.assertTrue(ban_cutout_ok["passed"], ban_cutout_ok)
        self.assertIn("locked-off static 2D composition, zero camera zoom, no perspective drift", ban_cutout_ok["compiled_prompt"])

        # Empty/whitespace required clauses rejected.
        for kw in ("style_clause", "subject_clause", "camera_behavior", "lighting_clause"):
            params = {
                "style_clause": "cel", "subject_clause": "hero",
                "action_physics": "pivots and dashes forward",
                "camera_behavior": "locked", "lighting_clause": "warm key",
            }
            params[kw] = "   "
            with self.assertRaises(ValueError, msg=kw):
                compile_anti_stiffness_video_prompt(**params)  # type: ignore[arg-type]

        # Positive phrase match on unambiguous spring/dash/ZH phrases.
        ok_en = compile_anti_stiffness_video_prompt(
            style_clause="matte TV cel anime",
            subject_clause="young detective in dark coat",
            action_physics="pivots on wet asphalt, springs forward and dashes across alley",
            camera_behavior="subtle handheld follow",
            lighting_clause="single warm storefront key from screen-left",
            backend_id="google_flow_veo",
            max_clip_s=5.0,
        )
        self.assertTrue(ok_en["passed"], ok_en)
        self.assertIn("spring", ok_en["momentum_hits"])
        self.assertIn("dash", ok_en["momentum_hits"])

        with self.assertRaises(ValueError):
            compile_anti_stiffness_video_prompt(
                style_clause="s", subject_clause="c", action_physics="shifts weight",
                camera_behavior="locked", lighting_clause="key", max_clip_s=True,  # type: ignore[arg-type]
            )

    def test_release_audit_and_capabilities_integration(self) -> None:
        ok_acting = {"S01": {"passed": True}}
        ok_sharp = {"passed": True}
        ok_audio = {"passed": True}

        self.assertTrue(evaluate_whole_film_release(
            ok_acting, sharpness_report=ok_sharp, audio_report=ok_audio,
            real_video_authenticity_report={"passed": True},
        )["overall_pass"])
        r_fail = evaluate_whole_film_release(
            ok_acting, sharpness_report=ok_sharp, audio_report=ok_audio,
            real_video_authenticity_report={"passed": False},
        )
        self.assertFalse(r_fail["overall_pass"])
        self.assertIn("real_video_authenticity", r_fail["failed_gates"])

        for bid in ("google_flow_veo", "byo_multishot_api"):
            self.assertIn("Apache-2.0 covers the local adapter interface only", ENGINE_CAPABILITY_REGISTRY[bid]["notes"])
        veo = assert_backend_allowed("google_flow_veo", "apache_only", region="DE")
        self.assertTrue(veo["byo_api_adapter"])
        self.assertTrue(veo["supports_start_end_frames"])
        self.assertEqual(veo["recommended_max_clip_s"], 5.0)
        self.assertEqual(veo["vram_est_mib"], 0)
        self.assertEqual(assert_backend_allowed("framepack_local", "apache_only", region="US")["vram_est_mib"], 6144)
        allowed = resolve_allowed_backends(apache_only=True)
        self.assertIn("google_flow_veo", allowed)
        self.assertIn("framepack_local", allowed)

    def test_open_koma_qa_provenance_cli_and_apache_only(self) -> None:
        qa_script = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        with tempfile.TemporaryDirectory(prefix="koma_prov_") as td:
            td_p = Path(td)
            ok_p = td_p / "prov_ok.json"
            ok_p.write_bytes(
                (json.dumps([
                    {"shot_id": "S01", "render_source": "video_diffusion", "backend_id": "google_flow_veo"},
                    {"shot_id": "S02", "render_source": "video_diffusion", "backend_id": "wan22_ti2v_5b"},
                ], allow_nan=False) + "\n").encode("utf-8")
            )
            pr_ok = _run_py(qa_script, "--provenance", str(ok_p), "--apache-only", "--json")
            self.assertEqual(pr_ok.returncode, 0, pr_ok.stderr or pr_ok.stdout)
            d_ok = json.loads(pr_ok.stdout, parse_constant=_reject_nonfinite)
            self.assertTrue(d_ok["passed"])

            h3_p = td_p / "prov_h3.json"
            h3_p.write_bytes(
                (json.dumps([
                    {"shot_id": "S01", "render_source": "video_diffusion", "backend_id": "minimax_h3_a2"},
                ], allow_nan=False) + "\n").encode("utf-8")
            )
            pr_h3 = _run_py(qa_script, "--provenance", str(h3_p), "--apache-only", "--json")
            self.assertEqual(pr_h3.returncode, 1)
            d_h3 = json.loads(pr_h3.stdout, parse_constant=_reject_nonfinite)
            self.assertFalse(d_h3["passed"])
            self.assertIn("non_apache_backend:minimax_h3_a2", d_h3["checks"][0]["errors"])

            bad_p = td_p / "prov_bad.json"
            bad_p.write_bytes(
                (json.dumps({
                    "deliverable_kind": "final_video",
                    "shot_manifest": [
                        {"shot_id": "S01", "render_source": "pillow_affine", "backend_id": "pillow", "used_fallback": True},
                    ],
                }, allow_nan=False) + "\n").encode("utf-8")
            )
            pr_bad = _run_py(qa_script, "--provenance", str(bad_p), "--json")
            self.assertEqual(pr_bad.returncode, 1)
            self.assertIn("provenance:fake_video_fallback_forbidden", json.loads(pr_bad.stdout)["checks"][0]["errors"])

            anim_p = td_p / "prov_anim_bad.json"
            anim_p.write_bytes(
                (json.dumps({
                    "deliverable_kind": "animatic",
                    "output_name": "drafts/final_1080p.mp4",
                    "shots": [{"shot_id": "S01", "render_source": "animatic_draft", "backend_id": "pillow"}],
                }, allow_nan=False) + "\n").encode("utf-8")
            )
            pr_anim = _run_py(qa_script, "--provenance", str(anim_p), "--json")
            self.assertEqual(pr_anim.returncode, 1)
            self.assertIn("provenance:animatic_misleading_filename", json.loads(pr_anim.stdout)["checks"][0]["errors"])


if __name__ == "__main__":
    unittest.main()
