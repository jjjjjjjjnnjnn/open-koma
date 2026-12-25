"""Unit tests for Wave L consistency workflows, 6-layer Satsuei compositor & critics."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from koma_h3.critic.freshness_audit import audit_character_and_env_coherence, audit_distinct_shot_prompts
from koma_h3.critic.lip_audit import audit_face_stiffness_and_sticker_mouth
from koma_h3.runtime._consistency_specs import (
    DEFAULT_HARMONIZER_VAE,
    DEFAULT_NETAYUME_CLIP,
    DEFAULT_NETAYUME_UNET,
    DualMasterAssetSpec,
    validate_distinct_shot_motion_prompts,
)
from koma_h3.runtime._consistency_workflows import (
    build_batch_style_harmonizer_workflows,
    build_dual_ref_shot_workflow,
    build_style_harmonizer_img2img_workflow,
)
from koma_h3.satsuei.compositor import (
    SatsueiFilmConfig,
    apply_colored_lineart_softening,
    apply_depth_bokeh,
    apply_dual_radius_bloom_and_dust,
    apply_light_wrap,
    apply_satsuei_film_grade,
    compose_satsuei_frame,
)


def _make_sample_master_spec() -> DualMasterAssetSpec:
    return DualMasterAssetSpec(
        char_master_path="masters/char_akari.png",
        char_prompt_anchor="1girl, navy bob hair, crimson scarf, amber eyes",
        env_master_path="masters/env_rooftop_night.png",
        env_prompt_anchor="Japanese rooftop shrine railing, distant lanterns, crescent moon",
        lighting_palette_signature="cool indigo moonlight shadows, warm amber lantern rim light",
        prop_ref_path="masters/prop_brass_lantern.png",
        prop_prompt_anchor="brass hand lantern emitting warm amber glow",
    )


def _make_synthetic_anime_frame(h: int = 96, w: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(frame_u8, depth_f32, fg_alpha_f32)` with black ink edges and bright lamp."""
    frame = np.zeros((h, w, 3), dtype=np.float32)
    # Cool indigo sky background with a textured high-frequency checkerboard strip.
    frame[:, :, 0] = 0.10
    frame[:, :, 1] = 0.16
    frame[:, :, 2] = 0.34
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // 4) + (yy // 4)) % 2).astype(np.float32)
    frame[:40, :, 0] += 0.12 * checker[:40, :]
    frame[:40, :, 1] += 0.15 * checker[:40, :]
    frame[:40, :, 2] += 0.22 * checker[:40, :]

    # Bright warm lantern highlight in upper-right background.
    frame[10:28, 92:114, :] = (1.0, 0.92, 0.72)

    # Foreground character silhouette block with textured detail + pure-black ink border.
    fg_alpha = np.zeros((h, w), dtype=np.float32)
    fg_alpha[28:92, 36:90] = 1.0
    frame[30:90, 38:88, :] = (0.76, 0.60, 0.56)
    # High-frequency stripe inside focus plane to verify bokeh sharpness retention.
    stripe = (((xx // 3) % 2) == 0).astype(np.float32)
    frame[42:78, 44:82, 0] = 0.72 - 0.18 * stripe[42:78, 44:82]
    frame[42:78, 44:82, 1] = 0.54 - 0.14 * stripe[42:78, 44:82]
    frame[42:78, 44:82, 2] = 0.52 - 0.10 * stripe[42:78, 44:82]

    # Pure-black #000000 ink outline around silhouette.
    frame[28:31, 36:90, :] = 0.0
    frame[89:92, 36:90, :] = 0.0
    frame[28:92, 36:39, :] = 0.0
    frame[28:92, 87:90, :] = 0.0

    depth = np.full((h, w), 0.92, dtype=np.float32)  # far background
    depth[28:92, 36:90] = 0.45  # subject in focus
    frame_u8 = np.clip(np.round(frame * 255.0), 0, 255).astype(np.uint8)
    return frame_u8, depth, fg_alpha


def _make_portrait_shot(
    *,
    h: int = 96,
    w: int = 128,
    bg_rgb: tuple[float, float, float] = (0.28, 0.34, 0.44),
    outfit_rgb: tuple[float, float, float] = (0.75, 0.22, 0.26),
    hair_rgb: tuple[float, float, float] = (0.20, 0.24, 0.36),
    alt_bg_pattern: bool = False,
    illuminant_gain: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Build deterministic portrait shot with structured background and distinct outfit."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, :] = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)

    if not alt_bg_pattern:
        # Horizontal rooftop railing & vertical pillar structure.
        img[24:28, :, :] *= 0.55
        img[36:40, :, :] *= 0.55
        img[:, 10:18, :] *= 0.72
        img[:, 108:116, :] *= 0.72
        img[8:20, 102:118, :] = np.clip(np.asarray(bg_rgb) * 1.45, 0.0, 1.0)
    else:
        # Completely different diagonal stripe/arch indoor layout.
        yy, xx = np.mgrid[0:h, 0:w]
        diag = (((xx + yy) // 8) % 2) == 0
        img[diag] *= 0.45
        img[56:88, 4:24, :] = (0.12, 0.78, 0.38)

    # Central character head/hair + torso outfit.
    img[22:42, 46:82, :] = np.asarray(hair_rgb, dtype=np.float32).reshape(1, 1, 3)
    img[42:58, 50:78, :] = (0.86, 0.74, 0.68)
    img[58:88, 40:88, :] = np.asarray(outfit_rgb, dtype=np.float32).reshape(1, 1, 3)

    gain = np.asarray(illuminant_gain, dtype=np.float32).reshape(1, 1, 3)
    return np.clip(np.round(img * gain * 255.0), 0, 255).astype(np.uint8)


class TestWaveLHygieneAndEncoding(unittest.TestCase):
    def _owned_files(self) -> list[Path]:
        return [
            _REPO_ROOT / "koma_h3" / "runtime" / "_consistency_specs.py",
            _REPO_ROOT / "koma_h3" / "satsuei" / "compositor.py",
            _REPO_ROOT / "koma_h3" / "critic" / "freshness_audit.py",
            Path(__file__).resolve(),
        ]

    def test_zero_legacy_studio_literal_and_utf8_lf(self) -> None:
        forbidden = "video" + "_studio"
        for path in self._owned_files():
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {path}")
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {path}")
            text = raw.decode("utf-8")
            self.assertNotIn(forbidden, text.lower(), f"Forbidden token in {path}")

    def test_lazy_import_hygiene(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(_REPO_ROOT)!r}); "
            "import koma_h3.runtime._consistency_specs; "
            "import koma_h3.satsuei.compositor; "
            "import koma_h3.critic.freshness_audit; "
            "bad = [m for m in ('torch','cv2','scipy','PIL','diffusers') if m in sys.modules]; "
            "print(','.join(bad)); "
            "assert not bad, bad"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")


class TestMultishotConsistency(unittest.TestCase):
    def test_dual_master_spec_and_prompt_composition(self) -> None:
        spec = _make_sample_master_spec()
        prompt = spec.compose_shot_prompt("turns toward the lantern in surprise", camera_note="MCU 50mm")
        self.assertIn("CHAR_master", prompt)
        self.assertIn("ENV_master", prompt)
        self.assertIn("image3", prompt)
        self.assertIn("cool indigo moonlight", prompt)
        self.assertIn("No subtitles", prompt)
        json.dumps(spec.to_dict(), allow_nan=False)

        with self.assertRaises(ValueError):
            DualMasterAssetSpec(
                char_master_path="   ",
                char_prompt_anchor="ok",
                env_master_path="env.png",
                env_prompt_anchor="ok",
                lighting_palette_signature="sig",
            )
        with self.assertRaises(ValueError):
            DualMasterAssetSpec(
                char_master_path="c.png",
                char_prompt_anchor="ok",
                env_master_path="e.png",
                env_prompt_anchor="ok",
                lighting_palette_signature="sig",
                prop_ref_path="   ",
            )

    def test_dual_ref_workflow_wiring_and_defaults(self) -> None:
        spec = _make_sample_master_spec()
        wf = build_dual_ref_shot_workflow(
            edit_prompt="Akari looks back over her shoulder at the moonlight",
            master_spec=spec,
        )
        json.dumps(wf, ensure_ascii=False, allow_nan=False)

        class_types = [node["class_type"] for node in wf.values()]
        self.assertNotIn("LoraLoaderModelOnly", class_types)
        self.assertEqual(wf["7"]["class_type"], "LoadImage")
        self.assertEqual(wf["7"]["inputs"]["image"], "masters/char_akari.png")
        self.assertEqual(wf["7b"]["class_type"], "LoadImage")
        self.assertEqual(wf["7b"]["inputs"]["image"], "masters/env_rooftop_night.png")
        self.assertEqual(wf["7c"]["class_type"], "LoadImage")
        self.assertEqual(wf["7c"]["inputs"]["image"], "masters/prop_brass_lantern.png")

        pos_node = wf["8"]
        neg_node = wf["9"]
        self.assertEqual(pos_node["class_type"], "TextEncodeQwenImageEditPlus")
        self.assertEqual(pos_node["inputs"]["image1"], ["7", 0])
        self.assertEqual(pos_node["inputs"]["image2"], ["7b", 0])
        self.assertEqual(pos_node["inputs"]["image3"], ["7c", 0])
        self.assertEqual(neg_node["inputs"]["image1"], ["7", 0])
        self.assertEqual(neg_node["inputs"]["image2"], ["7b", 0])
        self.assertEqual(neg_node["inputs"]["image3"], ["7c", 0])

        sampler = wf["11"]["inputs"]
        self.assertEqual(sampler["steps"], 20)
        self.assertAlmostEqual(sampler["cfg"], 3.8, places=5)
        self.assertAlmostEqual(sampler["denoise"], 1.0, places=5)

    def test_dual_ref_workflow_without_ref3_and_forbidden_lora_rejection(self) -> None:
        wf = build_dual_ref_shot_workflow(
            edit_prompt="Close-up under lantern light",
            ref_image1_filename="char.png",
            ref_image2_filename="env.png",
            steps=16,
            angles_lora_name="qwen-image-edit-2511-multiple-angles-lora.safetensors",
        )
        self.assertNotIn("7c", wf)
        self.assertNotIn("image3", wf["8"]["inputs"])
        self.assertEqual(wf["2"]["class_type"], "LoraLoaderModelOnly")

        for bad_kwargs in (
            {"lora_name": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"},
            {"anime_lora_name": "Qwen-Image-Edit-2511-Anime-2000.safetensors"},
            {"angles_lora_name": "custom_lightning_4steps.safetensors"},
            {"extra_loras": [("my-anime-2000-style.safetensors", 0.5)]},
            {"extra_loras": [{"lora_name": "fast-lightning-v2.safetensors", "strength_model": 0.8}]},
        ):
            with self.assertRaises(ValueError):
                build_dual_ref_shot_workflow(
                    edit_prompt="test",
                    ref_image1_filename="char.png",
                    ref_image2_filename="env.png",
                    **bad_kwargs,
                )

        for bad_steps in (4, 15, 21, True):
            with self.assertRaises(ValueError):
                build_dual_ref_shot_workflow(
                    edit_prompt="test",
                    ref_image1_filename="char.png",
                    ref_image2_filename="env.png",
                    steps=bad_steps,  # type: ignore[arg-type]
                )

    def test_style_harmonizer_img2img_workflow(self) -> None:
        wf = build_style_harmonizer_img2img_workflow(
            input_image_filename="shots/s01_raw.png",
            positive_prompt="unified crisp thin anime lineart, cel shading, luminous eyes",
        )
        json.dumps(wf, ensure_ascii=False, allow_nan=False)
        self.assertEqual(wf["1"]["inputs"]["unet_name"], DEFAULT_NETAYUME_UNET)
        self.assertEqual(wf["4"]["inputs"]["clip_name"], DEFAULT_NETAYUME_CLIP)
        self.assertEqual(wf["4"]["inputs"]["type"], "lumina2")
        self.assertEqual(wf["8"]["inputs"]["vae_name"], DEFAULT_HARMONIZER_VAE)
        self.assertEqual(wf["7"]["class_type"], "LoadImage")
        self.assertEqual(wf["9"]["class_type"], "VAEEncode")
        self.assertEqual(wf["10"]["inputs"]["latent_image"], ["9", 0])
        self.assertAlmostEqual(wf["10"]["inputs"]["denoise"], 0.24, places=5)
        self.assertGreaterEqual(wf["10"]["inputs"]["steps"], 24)
        self.assertLessEqual(wf["10"]["inputs"]["steps"], 28)

        for bad_denoise in (0.0, -0.1, 0.51, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                build_style_harmonizer_img2img_workflow(
                    input_image_filename="s01.png",
                    positive_prompt="style unify",
                    denoise=bad_denoise,
                )
        for bad_steps in (23, 29):
            with self.assertRaises(ValueError):
                build_style_harmonizer_img2img_workflow(
                    input_image_filename="s01.png",
                    positive_prompt="style unify",
                    steps=bad_steps,
                )

        batch = build_batch_style_harmonizer_workflows(
            ["s01.png", "s02.png", "s03.png"],
            positive_prompt="shared line weight and cel shading",
            steps=24,
            denoise=0.5,
        )
        self.assertEqual(len(batch), 3)
        self.assertEqual(batch[0]["10"]["inputs"]["seed"], batch[2]["10"]["inputs"]["seed"])
        self.assertEqual(batch[0]["10"]["inputs"]["denoise"], 0.5)

    def test_validate_distinct_shot_motion_prompts(self) -> None:
        ok = validate_distinct_shot_motion_prompts(
            ["Slow push-in as Akari exhales", "Pan left revealing the shrine bell"],
            prompt_cache_keys=["cache_s01.pt", "cache_s02.pt"],
            shot_ids=["S01", "S02"],
        )
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["defects"], [])

        dup_p = validate_distinct_shot_motion_prompts(
            ["Slow push-in", "  slow   push-in  "],
            shot_ids=["S01", "S02"],
        )
        self.assertFalse(dup_p["passed"])
        self.assertIn("reused_identical_motion_prompt", dup_p["defects"])
        self.assertEqual(dup_p["duplicate_prompt_pairs"], [("S01", "S02")])

        dup_k = validate_distinct_shot_motion_prompts(
            ["Unique prompt A", "Unique prompt B"],
            prompt_cache_keys=["shared.pt", "shared.pt"],
            shot_ids=["S01", "S02"],
        )
        self.assertFalse(dup_k["passed"])
        self.assertEqual(dup_k["duplicate_cache_key_pairs"], [("S01", "S02")])


class TestSatsueiCompositor(unittest.TestCase):
    def test_depth_bokeh_preserves_focus_plane_and_blurs_bg(self) -> None:
        frame_u8, depth, _ = _make_synthetic_anime_frame()
        out = apply_depth_bokeh(frame_u8, depth, focus_depth=0.45, blur_strength=4.0, dof_width=0.10)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, frame_u8.shape)

        # Compare mean horizontal gradient magnitude in focus band vs blurred far band.
        orig_f = frame_u8.astype(np.float32)
        out_f = out.astype(np.float32)
        bg_orig = float(np.mean(np.abs(np.diff(orig_f[:24, :70], axis=1))))
        bg_out = float(np.mean(np.abs(np.diff(out_f[:24, :70], axis=1))))
        fg_orig = float(np.mean(np.abs(np.diff(orig_f[45:75, 46:80], axis=1))))
        fg_out = float(np.mean(np.abs(np.diff(out_f[45:75, 46:80], axis=1))))
        self.assertLess(bg_out, bg_orig * 0.65)
        self.assertGreater(fg_out, fg_orig * 0.92)

    def test_light_wrap_brightens_fg_edge_from_bright_bg(self) -> None:
        frame_u8, _, fg_alpha = _make_synthetic_anime_frame()
        bg_bright = np.full_like(frame_u8, 250)
        out = apply_light_wrap(frame_u8, fg_alpha, bg_blurred=bg_bright, strength=0.6, radius_px=6.0)
        self.assertEqual(out.dtype, np.uint8)
        # Edge inside foreground gets lifted significantly more than deep interior.
        edge_delta = float(np.mean(out[32:40, 82:87].astype(np.float32) - frame_u8[32:40, 82:87].astype(np.float32)))
        bg_delta = float(np.mean(np.abs(out[:20, :20].astype(np.float32) - frame_u8[:20, :20].astype(np.float32))))
        self.assertGreater(edge_delta, 15.0)
        self.assertLess(bg_delta, 1.0)

    def test_colored_lineart_softening_lifts_pure_black_ink(self) -> None:
        frame_u8, _, _ = _make_synthetic_anime_frame()
        out = apply_colored_lineart_softening(frame_u8, tint_rgb=(0.30, 0.16, 0.36), strength=0.75)
        # Pure black border ink row should now carry warm/violet ambient chromaticity (> 0).
        ink_orig = frame_u8[29, 45:80].astype(np.float32)
        ink_out = out[29, 45:80].astype(np.float32)
        self.assertEqual(float(np.mean(ink_orig)), 0.0)
        self.assertGreater(float(np.mean(ink_out)), 10.0)
        # Line remains distinctly darker than adjacent fill.
        fill_out = float(np.mean(out[45:60, 45:60].astype(np.float32)))
        self.assertLess(float(np.mean(ink_out)), fill_out * 0.65)

    def test_dual_radius_bloom_and_deterministic_dust(self) -> None:
        frame_u8, _, _ = _make_synthetic_anime_frame()
        a0 = apply_dual_radius_bloom_and_dust(frame_u8, frame_idx=0, dust_count=20, dust_seed=77)
        a0_repeat = apply_dual_radius_bloom_and_dust(frame_u8, frame_idx=0, dust_count=20, dust_seed=77)
        a5 = apply_dual_radius_bloom_and_dust(frame_u8, frame_idx=5, dust_count=20, dust_seed=77)
        np.testing.assert_array_equal(a0, a0_repeat)
        self.assertFalse(np.array_equal(a0, a5))
        # Pixels just outside the bright upper-right lamp should brighten due to bloom halo.
        halo_orig = float(np.mean(frame_u8[12:26, 86:91].astype(np.float32)))
        halo_out = float(np.mean(a0[12:26, 86:91].astype(np.float32)))
        self.assertGreater(halo_out, halo_orig + 5.0)

    def test_film_grade_mood_and_validation(self) -> None:
        grad = np.tile(np.linspace(0.0, 1.0, 64, dtype=np.float32)[None, :, None], (32, 1, 3))
        graded = apply_satsuei_film_grade(
            grad, mood="night_amber_moonlight", grade_strength=0.9, vignette_strength=0.0, grain_strength=0.0
        )
        self.assertEqual(graded.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(graded)))
        # Shadows cooler (B > R), highlights warmer (R > B).
        self.assertGreater(float(np.mean(graded[:, 4:10, 2])), float(np.mean(graded[:, 4:10, 0])))
        self.assertGreater(float(np.mean(graded[:, 54:62, 0])), float(np.mean(graded[:, 54:62, 2])))

        with self.assertRaises(ValueError):
            apply_satsuei_film_grade(grad, mood="nonexistent_mood")

    def test_compose_satsuei_frame_dtypes_and_rgba_preservation(self) -> None:
        frame_u8, depth, fg_alpha = _make_synthetic_anime_frame()
        cfg = SatsueiFilmConfig()
        json.dumps(cfg.to_dict(), allow_nan=False)

        out_u8 = compose_satsuei_frame(frame_u8, depth_map=depth, fg_alpha=fg_alpha, frame_idx=3, config=cfg)
        self.assertEqual(out_u8.dtype, np.uint8)
        self.assertEqual(out_u8.shape, frame_u8.shape)

        alpha_ch = np.full((frame_u8.shape[0], frame_u8.shape[1], 1), 187, dtype=np.uint8)
        rgba = np.concatenate([frame_u8, alpha_ch], axis=-1)
        out_rgba = compose_satsuei_frame(rgba, depth_map=depth, fg_alpha=fg_alpha, frame_idx=3, config=cfg)
        self.assertEqual(out_rgba.dtype, np.uint8)
        self.assertEqual(out_rgba.shape, rgba.shape)
        np.testing.assert_array_equal(out_rgba[..., 3], alpha_ch[..., 0])

        f32 = frame_u8.astype(np.float32) / 255.0
        out_f32 = compose_satsuei_frame(f32, depth_map=depth, fg_alpha=fg_alpha, frame_idx=3, config=cfg)
        self.assertEqual(out_f32.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out_f32)))
        self.assertGreaterEqual(float(np.min(out_f32)), 0.0)
        self.assertLessEqual(float(np.max(out_f32)), 1.0)


class TestWaveLCritics(unittest.TestCase):
    def test_face_stiffness_and_sticker_mouth_negative_and_positive(self) -> None:
        h, w = 96, 96
        mouth_roi = (36, 56, 60, 72)

        # Negative case: completely frozen head/brows with binary sharp rectangle mouth flapping.
        bad = np.full((12, h, w, 3), 0.72, dtype=np.float32)
        bad[:, 20:42, 24:72, :] = 0.22  # static eyes/brows band
        for t in range(12):
            if t % 2 == 1:
                bad[t, 56:72, 36:60, :] = 0.12  # hard binary sticker swap right up to ROI edge
        res_bad = audit_face_stiffness_and_sticker_mouth(bad, mouth_roi=mouth_roi)
        json.dumps(res_bad, allow_nan=False)
        self.assertFalse(res_bad["passed"])
        self.assertIn("stiff_sticker_mouth_detected", res_bad["defects"])

        # Positive case: subtle head/brow breathing motion + smooth half-open mouth ramp.
        good = np.full((12, h, w, 3), 0.72, dtype=np.float32)
        open_levels = [0.0, 0.35, 0.70, 0.95, 0.60, 0.25, 0.0, 0.40, 0.80, 0.50, 0.20, 0.0]
        yy, xx = np.mgrid[56:72, 36:60]
        cy, cx = 64.0, 48.0
        dist = np.sqrt(((yy - cy) / 7.5) ** 2 + ((xx - cx) / 11.0) ** 2)
        feather = np.clip(1.0 - dist, 0.0, 1.0)[..., None]
        for t in range(12):
            head_shift = 0.012 * np.sin(t * 0.7)
            brow_shift = 0.018 * np.cos(t * 0.8)
            good[t, :, :, :] += head_shift
            good[t, 20:42, 24:72, :] = np.clip(0.24 + brow_shift, 0.0, 1.0)
            good[t, 56:72, 36:60, :] = np.clip(
                good[t, 56:72, 36:60, :] * (1.0 - feather * open_levels[t] * 0.65), 0.0, 1.0
            )
        good = np.clip(good, 0.0, 1.0)
        res_good = audit_face_stiffness_and_sticker_mouth(good, mouth_roi=mouth_roi)
        json.dumps(res_good, allow_nan=False)
        self.assertTrue(res_good["passed"], res_good)
        self.assertEqual(res_good["defects"], [])

    def test_character_and_env_coherence_lighting_robust_and_swap_detection(self) -> None:
        # Positive: identical character & environment under intentional warm vs cool contrast.
        warm = _make_portrait_shot(illuminant_gain=(1.18, 1.00, 0.78))
        cool = _make_portrait_shot(illuminant_gain=(0.78, 0.98, 1.20))
        res_ok = audit_character_and_env_coherence(
            [warm, cool],
            char_rois=[(40, 22, 88, 88), (40, 22, 88, 88)],
            shot_ids=["S01_warm", "S02_cool"],
        )
        json.dumps(res_ok, allow_nan=False)
        self.assertTrue(res_ok["passed"], res_ok)
        self.assertGreater(res_ok["max_raw_lighting_shift"], 0.05)

        # Negative A: wholesale outfit swap (red jacket -> bright blue jacket).
        base = _make_portrait_shot(outfit_rgb=(0.82, 0.16, 0.18))
        swapped_outfit = _make_portrait_shot(outfit_rgb=(0.14, 0.30, 0.88))
        res_outfit = audit_character_and_env_coherence(
            [base, swapped_outfit],
            char_rois=[(40, 58, 88, 88), (40, 58, 88, 88)],
            shot_ids=["S01", "S02"],
        )
        self.assertFalse(res_outfit["passed"], res_outfit)
        self.assertIn("character_identity_or_outfit_swap_detected", res_outfit["defects"])

        # Negative B: wholesale background swap.
        swapped_bg = _make_portrait_shot(bg_rgb=(0.16, 0.56, 0.24), alt_bg_pattern=True)
        res_bg = audit_character_and_env_coherence(
            [base, swapped_bg],
            char_rois=[(40, 22, 88, 88), (40, 22, 88, 88)],
            shot_ids=["S01", "S02"],
        )
        self.assertFalse(res_bg["passed"], res_bg)
        self.assertIn("environment_coherence_mismatch", res_bg["defects"])

    def test_audit_distinct_shot_prompts_pinned_signature_and_behavior(self) -> None:
        sig = inspect.signature(audit_distinct_shot_prompts)
        self.assertEqual(list(sig.parameters.keys()), ["shot_prompts", "prompt_cache_keys", "shot_ids"])
        self.assertEqual(sig.parameters["prompt_cache_keys"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(sig.parameters["shot_ids"].kind, inspect.Parameter.KEYWORD_ONLY)

        ok = audit_distinct_shot_prompts(
            ["Camera glides left past lanterns", "Character tilts head upward"],
            prompt_cache_keys=["k01.pt", "k02.pt"],
            shot_ids=["S01", "S02"],
        )
        json.dumps(ok, allow_nan=False)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["duplicate_prompt_pairs"], [])
        self.assertEqual(ok["duplicate_cache_key_pairs"], [])

        bad = audit_distinct_shot_prompts(
            ["Character breathes softly", "Character breathes softly", "Lantern sways in wind"],
            prompt_cache_keys=["a.pt", "b.pt", "a.pt"],
            shot_ids=["S01", "S02", "S03"],
        )
        json.dumps(bad, allow_nan=False)
        self.assertFalse(bad["passed"])
        self.assertIn("reused_identical_motion_prompt", bad["defects"])
        self.assertEqual(bad["duplicate_prompt_pairs"], [("S01", "S02")])
        self.assertEqual(bad["duplicate_cache_key_pairs"], [("S01", "S03")])


if __name__ == "__main__":
    unittest.main()
