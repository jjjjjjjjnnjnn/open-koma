"""Unit tests for koma_h3.models.style_lora_recipe (zero torch, temp datasets)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.models import (
    SUPPORTED_FAMILIES,
    SUPPORTED_TRAINERS,
    audit_style_dataset,
    compile_lora_training_recipe,
)


def _make_distinct_image(idx: int, width: int, height: int, *, border_white: bool = False, flat: bool = False) -> Image.Image:
    rng = np.random.default_rng(1000 + idx)
    if flat:
        arr = np.full((height, width, 3), 128, dtype=np.uint8)
        return Image.fromarray(arr, mode="RGB")

    yy, xx = np.mgrid[0:height, 0:width]
    base_colors = [
        (36, 72, 128),
        (180, 62, 74),
        (42, 138, 102),
        (196, 140, 48),
        (110, 56, 148),
        (58, 148, 176),
    ]
    c0 = np.array(base_colors[idx % len(base_colors)], dtype=np.float32)
    c1 = np.array(base_colors[(idx + 2) % len(base_colors)], dtype=np.float32)
    t = ((xx / max(1, width - 1)) * 0.6 + (yy / max(1, height - 1)) * 0.4)[..., None]
    arr = c0 * (1.0 - t) + c1 * t

    # Draw distinct geometric shapes per index so dHashes differ widely
    cx = int(((idx * 73) % 70 + 15) / 100.0 * width)
    cy = int(((idx * 41) % 70 + 15) / 100.0 * height)
    rad = min(width, height) // (4 + (idx % 3))
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < rad ** 2
    shape_color = rng.integers(20, 210, size=(3,), dtype=np.int32)
    arr[mask] = shape_color

    # Diagonal bar offset for extra structure
    bar_w = max(8, width // 12)
    bar_mask = np.abs((xx - yy) - ((idx % 5) - 2) * (width // 6)) < bar_w
    arr[bar_mask] = np.clip(arr[bar_mask] * 0.45 + 30.0, 0, 200)

    # High-contrast cel-shaded sky/shadow bands so luma_std & 4-bit palette match real keyframes
    band_mask = (yy % max(16, height // (3 + (idx % 3)))) < (height // 10)
    arr[band_mask] = arr[band_mask] * 0.35 + 18.0
    accent_mask = ((xx * 3 + yy * 2 + idx * 53) % 190) < 35
    arr[accent_mask] = np.clip(arr[accent_mask] * 0.4 + 125.0, 0, 210)

    # Dark crisp border keeps border-luma safe unless border_white is requested
    arr = np.clip(arr, 12, 205).astype(np.uint8)
    if border_white:
        arr[:8, :, :] = 252
        arr[-8:, :, :] = 252
        arr[:, :8, :] = 252
        arr[:, -8:, :] = 252
    return Image.fromarray(arr, mode="RGB")


def _populate_clean_dataset(root: Path, count: int = 12, trigger: str = "koma_cel_v1") -> list[Path]:
    paths: list[Path] = []
    for i in range(count):
        if i % 3 == 0:
            w, h = 768, 512
        elif i % 3 == 1:
            w, h = 512, 768
        else:
            w, h = 640, 640
        im = _make_distinct_image(i, w, h)
        p = root / f"plate_{i:02d}.png"
        im.save(p, format="PNG")
        p.with_suffix(".txt").write_text(
            f"{trigger}, 2d cel-shaded anime keyframe, flat shadow block, clean ink lineart, scene {i}\n",
            encoding="utf-8",
            newline="\n",
        )
        paths.append(p)
    return paths


class TestStyleLoraRecipe(unittest.TestCase):
    def test_zero_torch_and_file_hygiene(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.models; "
            "import koma_h3.models.style_lora_recipe; "
            "assert 'torch' not in sys.modules, 'torch imported!'; "
            "print('ZERO_TORCH_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("ZERO_TORCH_OK", proc.stdout)

        phone_re = re.compile(r"\b(?:1[3-9]\d{9})\b")
        path_re = re.compile(r"[A-Za-z]:[/\\]{1,2}Users[/\\]")
        for rel in (
            "koma_h3/models/__init__.py",
            "koma_h3/models/style_lora_recipe.py",
            "tests/test_style_lora_recipe.py",
        ):
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r\n", raw, f"CRLF in {rel}")
            txt = raw.decode("utf-8")
            self.assertIsNone(path_re.search(txt), f"user-home path in {rel}")
            self.assertEqual(phone_re.findall(txt), [], f"phone regex hit in {rel}")

    def test_audit_passes_clean_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "clean_style_ds"
            root.mkdir()
            _populate_clean_dataset(root, count=12, trigger="koma_cel_v1")
            res = audit_style_dataset(root, trigger_token="koma_cel_v1", min_images=12, max_images=40)
            self.assertTrue(res["pass"], res["errors"])
            self.assertEqual(res["image_count"], 12)
            self.assertEqual(res["aspect_coverage"], {"portrait": 4, "square": 4, "landscape": 4})
            self.assertEqual(res["near_duplicate_pairs"], [])
            self.assertEqual(res["border_blowout_images"], [])
            self.assertEqual(res["low_palette_images"], [])
            self.assertEqual(res["low_resolution_images"], [])
            self.assertEqual(res["caption_stats"]["captioned_count"], 12)
            self.assertGreater(res["palette_stats"]["hue_entropy_bits"], 1.2)
            # Strict RFC-8259 check
            dumped = json.dumps(res, allow_nan=False)
            self.assertNotIn(str(Path(td)), dumped)

    def test_audit_catches_all_failure_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "bad_style_ds"
            root.mkdir()
            paths = _populate_clean_dataset(root, count=10, trigger="akira_ink_01")

            # 1) Too few images (<12)
            # 2) Near-duplicate copy of plate_00
            dup = root / "plate_00_dup.png"
            dup.write_bytes(paths[0].read_bytes())
            dup.with_suffix(".txt").write_text("akira_ink_01 duplicate frame\n", encoding="utf-8")

            # 3) Pure-white border blowout
            _make_distinct_image(99, 640, 640, border_white=True).save(root / "white_border.png")
            (root / "white_border.txt").write_text("akira_ink_01 bright border\n", encoding="utf-8")

            # 4) Flat low-palette blank frame
            _make_distinct_image(100, 640, 640, flat=True).save(root / "flat_blank.png")
            (root / "flat_blank.txt").write_text("akira_ink_01 blank\n", encoding="utf-8")

            # 5) Low resolution
            _make_distinct_image(101, 256, 256).save(root / "tiny.png")
            (root / "tiny.txt").write_text("akira_ink_01 tiny\n", encoding="utf-8")

            # 6) Missing caption
            _make_distinct_image(102, 640, 640).save(root / "no_caption.png")

            # 7) Forbidden AI-plastic term + local path + missing trigger
            paths[1].with_suffix(".txt").write_text(
                "3d glossy plastic skin rendered from D:\\private\\refs\\x.png\n",
                encoding="utf-8",
            )

            # 8) Empty caption
            paths[2].with_suffix(".txt").write_text("   \n", encoding="utf-8")

            # Also verify min_images failure on a small folder first
            small_dir = Path(td) / "small_ds"
            small_dir.mkdir()
            _populate_clean_dataset(small_dir, count=3, trigger="akira_ink_01")
            res_small = audit_style_dataset(small_dir, "akira_ink_01", min_images=12, max_images=40)
            self.assertFalse(res_small["pass"])
            self.assertTrue(any("min_images" in e for e in res_small["errors"]))

            # Trigger-token hygiene rejection
            res_bad_tok = audit_style_dataset(root, "anime", min_images=12, max_images=40)
            self.assertFalse(res_bad_tok["trigger_token_valid"])

            res = audit_style_dataset(root, "akira_ink_01", min_images=12, max_images=40)
            self.assertFalse(res["pass"])
            self.assertTrue(len(res["near_duplicate_pairs"]) >= 1)
            self.assertIn("white_border.png", res["border_blowout_images"])
            self.assertIn("flat_blank.png", res["low_palette_images"])
            self.assertIn("tiny.png", res["low_resolution_images"])
            self.assertIn("no_caption.png", res["caption_stats"]["missing_captions"])
            self.assertIn("plate_02.png", res["caption_stats"]["empty_captions"])
            self.assertIn("plate_01.png", res["caption_stats"]["missing_trigger_captions"])
            self.assertTrue(len(res["caption_stats"]["forbidden_term_hits"]) >= 1)
            self.assertIn("plate_01.png", res["caption_stats"]["local_path_hits"])

    def test_compile_recipes_all_families_trainers_and_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ds"
            root.mkdir()
            _populate_clean_dataset(root, count=16, trigger="ren_cel_v2")
            summary = audit_style_dataset(root, "ren_cel_v2", min_images=12, max_images=40)
            self.assertTrue(summary["pass"])

            for fam in SUPPORTED_FAMILIES:
                for tr in SUPPORTED_TRAINERS:
                    r8 = compile_lora_training_recipe(fam, 8, "ren_cel_v2", summary, trainer=tr)
                    r24 = compile_lora_training_recipe(fam, 24, "ren_cel_v2", summary, trainer=tr)

                    self.assertTrue(r8["dataset_ready"])
                    self.assertEqual(r8["vram_tier"], "8gb")
                    self.assertEqual(r8["hyperparams"]["rank"], 16)
                    self.assertEqual(r8["hyperparams"]["precision"], "fp8")
                    self.assertTrue(r8["hyperparams"]["gradient_checkpointing"])
                    self.assertGreater(r8["hyperparams"]["blocks_to_swap"], 0)

                    self.assertEqual(r24["vram_tier"], "24gb")
                    self.assertEqual(r24["hyperparams"]["rank"], 32)
                    self.assertEqual(r24["hyperparams"]["precision"], "bf16")
                    self.assertEqual(r24["hyperparams"]["blocks_to_swap"], 0)

                    if fam == "minimax_h3":
                        self.assertFalse(r8["is_apache_only"])
                        self.assertIn("MiniMax-H3", r8["weight_license"])
                    else:
                        self.assertTrue(r8["is_apache_only"])
                        self.assertEqual(r8["weight_license"], "Apache-2.0")

                    expected_fmt = "yaml" if tr == "ai_toolkit" else "toml"
                    self.assertEqual(r8["config_format"], expected_fmt)
                    self.assertIn("ren_cel_v2", r8["rendered_config"])
                    self.assertIsNone(re.search(r"[A-Za-z]:[/\\]{1,2}Users[/\\]", r8["rendered_config"]))
                    json.dumps(r8, allow_nan=False)

            with self.assertRaises(ValueError):
                compile_lora_training_recipe("unknown_model", 8, "ren_cel_v2", summary)
            with self.assertRaises(ValueError):
                compile_lora_training_recipe("wan22_apache", 8, "ren_cel_v2", summary, trainer="bad_trainer")
            with self.assertRaises(ValueError):
                compile_lora_training_recipe("wan22_apache", 8, "3d_glossy_style", summary)


if __name__ == "__main__":
    unittest.main()
