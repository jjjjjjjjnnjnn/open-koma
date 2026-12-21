#!/usr/bin/env python3
"""Offline verification tests for the open-koma promo video pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

PROMO_DIR = Path(__file__).resolve().parent
if str(PROMO_DIR) not in sys.path:
    sys.path.insert(0, str(PROMO_DIR))

from render_promo import (  # noqa: E402
    FilmPostGrade,
    FontBook,
    PromoRenderer,
    SlotManager,
)
from sound_engine import (  # noqa: E402
    measure_audio_metrics,
    render_audio_master,
)

# Irreversible lowercase SHA-256 digests of private/internal tokens (zero plaintext).
_FORBIDDEN_DIGESTS_BY_LEN: dict[int, set[str]] = {
    2: {"c0fb1bf32ba02e8f4a3413afe6f415f54039f643e9b0322b4bcd33c639657ab2"},
    3: {"454418c042c284505f1739f48ac8be6c9230990b728cb4ad7153147cba742d60"},
    4: {"c3d3125c2251dd9d2b7c04d6a36200f1b8e0863d337f128561d6d06298f19ac9"},
    7: {"faf3f03c10502555b73719ec737889f0c95a4104e49262e6561857bb20c1a8f1"},
    8: {
        "fb00f76a8e727b032088090b579058c781cf53cb8a7a722c74423a315139f292",
        "94cfebe368dce72503d763281fe1d64792648c70692296c14aa608fb04bc9f6c",
    },
    9: {"3dd09524fa961b68d71b0cae7b92bbc22bf8c80a1f8520002616899c53d0ebfe"},
    12: {"d8b2e6919aa8e9a44c21625cff1cfd015ae32d986428adb40ddf67071d58427a"},
    13: {"118017519e66c1dfbfc72f48176453924b9dc756a7c3a3e251828211fb7be9bf"},
    16: {"414e2a0f6107998dfbfbaa6d3ffc06b8f1297a5f80e8fd8bb0629d3dbd14271e"},
    17: {
        "b9de3101a085f9310e114687582fddd89fc4641d124204efd379f82ce4eb8ce0",
        "ac8ace2ae2eeb1b70cf29937767e0b5dc545d069cec22f80669598cd40085015",
    },
    19: {"72584f9f347e4fda40a9e7e289fda9b4345f6fca6ecfa512e94433869a5fb3fa"},
    27: {
        "abfdeadd982207f24fdea68bc9e20ee636e48d03018db208d695485aa3b08d47",
        "36de1b88176199033c6f77fcb3e2930d642bd12d9df241126cea6e35a4677b2e",
    },
    28: {"56100031996a5c1c0449a36b5c1beff3790cf350c691a83536ba772f25370f03"},
}

_HOME_LITERAL_RE = re.compile(
    r"(?:[A-Za-z]:\\+Users\\+[A-Za-z0-9_.\-]|/Users/[A-Za-z0-9_.\-]+|/home/[A-Za-z0-9_.\-]+)"
)
_PHONE_RE = re.compile(r"\b1[3-9]\d{9}\b")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_SRT_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}$")

_SLOP_TERMS = (
    "颠覆",
    "赋能",
    "重磅",
    "一站式",
    "game-changer",
    "revolutionize",
    "delve",
    "empower",
    "seamless",
    "comprehensive",
    "unlock",
)


def _iter_promo_text_files() -> list[Path]:
    exts = {".py", ".json", ".srt", ".md", ".html", ".js"}
    files: list[Path] = []
    for p in PROMO_DIR.rglob("*"):
        if "dist" in p.parts or "__pycache__" in p.parts:
            continue
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


class TestPromoPipeline(unittest.TestCase):
    def test_script_and_slots_schema(self) -> None:
        script = json.loads((PROMO_DIR / "script_en_zh.json").read_text(encoding="utf-8"))
        slots = json.loads((PROMO_DIR / "slots.json").read_text(encoding="utf-8"))

        self.assertEqual(script["brand"]["name"], "open-koma")
        self.assertEqual(script["brand"]["license"], "Apache-2.0")
        self.assertEqual(script["brand"]["github"], "github.com/jjjjjjjjnnjnn/open-koma")
        self.assertEqual(script["brand"]["huggingface"], "huggingface.co/JiajunRong/open-koma")

        # Locked verbatim EN & ZH slogans
        self.assertEqual(script["brand"]["slogans"]["en"]["headline"], "Your GPU, your director.")
        self.assertEqual(script["brand"]["slogans"]["zh"]["headline"], "你的显卡，你的导演。")

        for col in script["palette"].values():
            self.assertRegex(col, _HEX_RE)

        for fmt_key, expected_dur in (("16x9", 55.0), ("9x16", 45.0), ("teaser_12s", 12.0)):
            fmt = script["formats"][fmt_key]
            self.assertAlmostEqual(float(fmt["duration_s"]), expected_dur, places=2)
            self.assertGreaterEqual(len(fmt["scenes"]), 5)
            prev_end = 0.0
            for sc in fmt["scenes"]:
                s0, s1 = float(sc["start_s"]), float(sc["end_s"])
                self.assertGreater(s1, s0)
                self.assertGreaterEqual(s0, prev_end - 1e-6)
                prev_end = s1

        # Exact 0.40s silence drop before end-card
        for fmt_key in ("16x9", "9x16"):
            sil = script["formats"][fmt_key]["silence_drop"]
            self.assertAlmostEqual(float(sil["end_s"]) - float(sil["start_s"]), 0.40, places=3)

        self.assertIn("SLOT_01_STORYBOARD_FRAMES", slots["slots"])
        self.assertIn("SLOT_02_HERO_4K_CLIP", slots["slots"])
        self.assertIn("SLOT_03_BEFORE_AFTER_FIX", slots["slots"])
        self.assertIn("SLOT_04_4K_LOUPE_COMPARE", slots["slots"])
        # v0.1.1: all slots populated with tracked relative WebP showcase assets (zero placeholders)
        sb_slot = slots["slots"]["SLOT_01_STORYBOARD_FRAMES"]
        self.assertEqual(len(sb_slot["paths"]), 6)
        self.assertFalse(sb_slot["show_placeholder_badge"])
        for rel in sb_slot["paths"]:
            self.assertFalse(Path(rel).is_absolute())
            self.assertTrue((PROMO_DIR / rel).is_file(), f"Missing asset: {rel}")
        for sid, fields in (
            ("SLOT_02_HERO_4K_CLIP", ("path",)),
            ("SLOT_03_BEFORE_AFTER_FIX", ("before_path", "after_path")),
            ("SLOT_04_4K_LOUPE_COMPARE", ("base_path", "upscaled_path")),
        ):
            sc = slots["slots"][sid]
            self.assertFalse(sc["show_placeholder_badge"], f"Placeholder badge still enabled on {sid}")
            for f in fields:
                rel = sc[f]
                self.assertIsNotNone(rel, f"Unpopulated slot field {sid}.{f}")
                self.assertFalse(Path(rel).is_absolute())
                self.assertTrue((PROMO_DIR / rel).is_file(), f"Missing asset: {rel}")

    def test_subtitles_four_languages_valid(self) -> None:
        for lang in ("en", "zh", "de", "ja"):
            srt = PROMO_DIR / "subtitles" / f"{lang}.srt"
            self.assertTrue(srt.is_file(), f"Missing subtitle: {srt.name}")
            raw = srt.read_text(encoding="utf-8")
            blocks = [b.strip() for b in raw.strip().split("\n\n") if b.strip()]
            self.assertGreaterEqual(len(blocks), 8)
            for idx, blk in enumerate(blocks, start=1):
                lines = blk.splitlines()
                self.assertEqual(lines[0].strip(), str(idx))
                self.assertRegex(lines[1].strip(), _SRT_TIME_RE)
                self.assertTrue(len(" ".join(lines[2:]).strip()) > 3)

    def test_hot_swap_png_and_mp4_blending_and_path_safety(self) -> None:
        script = json.loads((PROMO_DIR / "script_en_zh.json").read_text(encoding="utf-8"))
        # Downscale test format copy so frame test executes quickly
        tiny_script = json.loads(json.dumps(script))
        tiny_script["formats"]["16x9"]["width"] = 480
        tiny_script["formats"]["16x9"]["height"] = 270
        fonts = FontBook()

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # Synthetic PNG with distinct cyan/tungsten quadrants (non-16:9 aspect to exercise cover-crop)
            png_arr = np.zeros((300, 300, 3), dtype=np.uint8)
            png_arr[:, :150] = (30, 140, 220)
            png_arr[:, 150:] = (240, 160, 70)
            png_path = tdir / "hero_swap.png"
            Image.fromarray(png_arr, mode="RGB").save(str(png_path))

            # Synthetic MP4 clip (12 frames @ 12fps)
            mp4_path = tdir / "before_swap.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, 12.0, (320, 240))
            for i in range(12):
                bgr = np.full((240, 320, 3), (20 + i * 12, 40, 180 - i * 8), dtype=np.uint8)
                writer.write(bgr)
            writer.release()

            slots_cfg = {
                "schema_version": "1.0",
                "defaults": {"post_grade": {"vignette_strength": 0.22, "grain_sigma": 0.016, "bloom_strength": 0.18, "bloom_threshold": 0.72, "color_cohesion": 0.14}},
                "slots": {
                    "SLOT_02_HERO_4K_CLIP": {"path": "hero_swap.png", "fit": "cover", "loop": True, "start_s": 0.0, "show_placeholder_badge": True},
                    "SLOT_03_BEFORE_AFTER_FIX": {"before_path": "before_swap.mp4", "after_path": "hero_swap.png", "fit": "cover", "loop": True, "start_s": 0.0, "show_placeholder_badge": True},
                    "SLOT_04_4K_LOUPE_COMPARE": {"base_path": "before_swap.mp4", "upscaled_path": "hero_swap.png", "fit": "cover", "loop": True, "start_s": 0.0, "show_placeholder_badge": True},
                },
            }
            s_path = tdir / "slots_swap.json"
            s_path.write_text(json.dumps(slots_cfg), encoding="utf-8")

            sm = SlotManager(s_path)
            try:
                self.assertFalse(sm.show_badge("SLOT_02_HERO_4K_CLIP", "path"))
                renderer = PromoRenderer(tiny_script, sm, fonts, "16x9", "en")
                f_hero = renderer.render_frame(int(6.0 * 30))
                f_crit = renderer.render_frame(int(18.0 * 30))
                f_loupe = renderer.render_frame(int(25.0 * 30))
                for fr in (f_hero, f_crit, f_loupe):
                    self.assertEqual(fr.shape, (270, 480, 3))
                    self.assertEqual(fr.dtype, np.uint8)
                    self.assertGreater(float(np.std(fr)), 12.0)

                # Post-grade cohesion works identically on arbitrary solid frame
                pg = FilmPostGrade(320, 180)
                flat = np.full((180, 320, 3), 0.5, dtype=np.float32)
                graded = pg.apply(flat, 3)
                self.assertEqual(graded.shape, flat.shape)
                self.assertGreater(float(np.std(graded)), 0.01)

                # Reject absolute path and directory traversal
                with self.assertRaises(ValueError):
                    sm._resolve_relative(str(png_path.resolve()))
                with self.assertRaises(ValueError):
                    sm._resolve_relative("../escape.png")
            finally:
                sm.close()

    def test_audio_master_invariants(self) -> None:
        script_path = PROMO_DIR / "script_en_zh.json"
        for lang in ("en", "zh"):
            wav = PROMO_DIR / "dist" / f"audio_master_{lang}.wav"
            if wav.is_file():
                m = measure_audio_metrics(wav, silence_start_s=48.6, silence_end_s=49.0)
                self.assertLessEqual(m["peak_dbfs"], -0.5)
                self.assertEqual(m["clip_ratio"], 0.0)
                self.assertIsNotNone(m["silence_peak_dbfs"])
                self.assertLessEqual(m["silence_peak_dbfs"], -55.0)
            else:
                with tempfile.TemporaryDirectory() as td:
                    out = Path(td) / f"test_{lang}.wav"
                    m = render_audio_master(script_path, "teaser_12s", out, lang=lang)
                    self.assertLessEqual(m["peak_dbfs"], -0.5)
                    self.assertEqual(m["clip_ratio"], 0.0)

        # Also validate live teaser synthesis + FFmpeg limiter in temp dir
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "teaser_check.wav"
            m = render_audio_master(script_path, "teaser_12s", out, lang="en")
            self.assertEqual(m["sample_rate"], 48000)
            self.assertEqual(m["channels"], 2)
            self.assertLessEqual(m["peak_dbfs"], -0.5)
            self.assertEqual(m["clip_ratio"], 0.0)

    def test_keynote_v2_two_layer_copy_and_jargon_gate(self) -> None:
        html_path = PROMO_DIR / "keynote_v2" / "scene.html"
        self.assertTrue(html_path.is_file())
        src = html_path.read_text(encoding="utf-8")

        # Extract Layer 1 hybrid hero copy strings (v3.1: headline/sub/promptText/shotLabels/beforeLbl/afterLbl/collapseLbl/endSub/cta*)
        hero_keys = (
            "headline",
            "sub",
            "promptText",
            "beforeLbl",
            "afterLbl",
            "collapseLbl",
            "endSub",
            "cta1Title",
            "cta1Sub",
            "cta2Title",
            "cta2Sub",
            "ledgerTitle",
            "ledgerStatus",
        )
        forbidden_hero_jargon = (
            "awe",
            "g1_identity",
            "unetloader",
            "dynamicvram",
            "eff_dps",
            "clopper",
            "conformal",
            "pareto",
            "seedvr2",
            "real-cugan",
            "json",
            "renderer_fn",
            "--4k",
            "cutoff",
            "17k+5",
        )
        for k in hero_keys:
            matches = re.findall(rf'{k}:\s*"([^"]*)"', src)
            self.assertGreaterEqual(len(matches), 2, f"Expected EN+ZH hero key {k}")
            for val in matches:
                low = val.lower()
                for j in forbidden_hero_jargon:
                    self.assertNotIn(j, low, f"Jargon '{j}' leaked into Layer 1 hero {k}: {val}")

        # Verify locked verbatim EN + ZH slogans in Act 7
        self.assertIn('headline: "Your GPU, your director."', src)
        self.assertIn('headline: "你的显卡，你的导演。"', src)
        self.assertIn("github.com/jjjjjjjjnnjnn/open-koma", src)
        self.assertIn("huggingface.co/JiajunRong/open-koma", src)

        # Verify Layer 2 quiet pro-signal margin copy carries exact honest engineering facts
        for token in (
            "Wish-Brain IR",
            "Pareto DAG",
            "AWE = 0.0",
            "25/25",
            "129.3 Hz",
            "RTX 5060 8 GB",
            "7.57 GB",
            "60/60",
            "DynamicVRAM GGUF",
            "MiniMax-H3",
            "SeedVR2-3B",
            "Real-CUGAN",
            "5-min CPU-only PR",
            "GB 45438-2025",
        ):
            self.assertIn(token, src, f"Missing Layer 2 pro-signal token: {token}")
        self.assertIn("演示画面含 AI 合成实测片段 · 遵循 GB 45438-2025 标识规范", src)
        self.assertNotIn("54/54", src)

        # Verify zero external CDN dependencies (100% offline self-contained)
        self.assertNotIn("https://fonts.googleapis.com", src)
        self.assertNotIn("https://cdn.", src)

    def test_keynote_v2_audio_and_manifest(self) -> None:
        v2_dir = PROMO_DIR / "keynote_v2"
        sys.path.insert(0, str(v2_dir))
        try:
            from sound_v3 import render_v3_audio  # noqa: E402
            from capture_60fps import _resolve_slots  # noqa: E402
        finally:
            if str(v2_dir) in sys.path:
                sys.path.remove(str(v2_dir))

        for lang in ("en", "zh"):
            wav = PROMO_DIR / "dist" / f"audio_master_v2_{lang}.wav"
            if wav.is_file():
                m = measure_audio_metrics(wav, silence_start_s=45.80, silence_end_s=46.20)
                self.assertEqual(m["sample_rate"], 48000)
                self.assertEqual(m["channels"], 2)
                self.assertLessEqual(m["peak_dbfs"], -0.5)
                self.assertEqual(m["clip_ratio"], 0.0)
                self.assertIsNotNone(m["silence_peak_dbfs"])
                self.assertLessEqual(m["silence_peak_dbfs"], -55.0)
            else:
                with tempfile.TemporaryDirectory() as td:
                    out = Path(td) / f"v3_{lang}.wav"
                    m = render_v3_audio("teaser_12s", out, lang=lang)
                    self.assertLessEqual(m["peak_dbfs"], -0.5)
                    self.assertEqual(m["clip_ratio"], 0.0)

        # Verify capture_60fps slot resolver blocks absolute paths & traversal
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            p_png = tdir / "ok.png"
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(str(p_png))
            cfg_ok = tdir / "slots_ok.json"
            cfg_ok.write_text(
                json.dumps({"slots": {"SLOT_02_HERO_4K_CLIP": {"path": "ok.png"}}}),
                encoding="utf-8",
            )
            self.assertIn("hero", _resolve_slots(cfg_ok))

            cfg_abs = tdir / "slots_abs.json"
            cfg_abs.write_text(
                json.dumps({"slots": {"SLOT_02_HERO_4K_CLIP": {"path": str(p_png.resolve())}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                _resolve_slots(cfg_abs)

            cfg_esc = tdir / "slots_esc.json"
            cfg_esc.write_text(
                json.dumps({"slots": {"SLOT_02_HERO_4K_CLIP": {"path": "../outside.png"}}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                _resolve_slots(cfg_esc)

        manifest_v2 = PROMO_DIR / "dist" / "render_manifest_v2.json"
        if manifest_v2.is_file():
            mv = json.loads(manifest_v2.read_text(encoding="utf-8"))
            self.assertEqual(mv["fps"], 60)
            for fname, exp_res, exp_dur in (
                ("open_koma_keynote_16x9_en.mp4", "1920x1080", 50.0),
                ("open_koma_keynote_16x9_zh.mp4", "1920x1080", 50.0),
                ("open_koma_short_9x16_en.mp4", "1080x1920", 42.0),
                ("open_koma_short_9x16_zh.mp4", "1080x1920", 42.0),
                ("open_koma_readme_teaser_12s.mp4", "1280x720", 12.0),
            ):
                entry = mv["videos"][fname]
                self.assertEqual(entry["resolution"], exp_res)
                self.assertAlmostEqual(float(entry["fps"]), 60.0, places=1)
                self.assertAlmostEqual(float(entry["duration_s"]), exp_dur, delta=0.15)
                self.assertEqual(entry["video_codec"], "h264")
                self.assertEqual(entry["audio_codec"], "aac")

            # Restored Midnight-Blue launch promo covers + archive obsidian keynote checks
            def _border_stats(arr_rgb: np.ndarray) -> tuple[float, float]:
                border = np.concatenate(
                    [
                        arr_rgb[:24, :, :].reshape(-1, 3),
                        arr_rgb[-24:, :, :].reshape(-1, 3),
                        arr_rgb[:, :24, :].reshape(-1, 3),
                        arr_rgb[:, -24:, :].reshape(-1, 3),
                    ],
                    axis=0,
                ).astype(np.float32)
                b_minus_r = float(np.mean(border[:, 2] - border[:, 0]))
                luma = float(np.mean(0.2126 * border[:, 0] + 0.7152 * border[:, 1] + 0.0722 * border[:, 2]))
                return b_minus_r, luma

            for cover_name in ("cover_16x9.png", "cover_9x16.png"):
                cp = PROMO_DIR / "dist" / cover_name
                if cp.is_file():
                    arr_c = np.asarray(Image.open(str(cp)).convert("RGB"))
                    _, luma = _border_stats(arr_c)
                    self.assertLessEqual(luma, 40.0, f"Unexpected bright border in {cover_name}: luma={luma:.2f}")

            for launch_mp4 in ("open_koma_launch_16x9_en.mp4", "open_koma_launch_16x9_zh.mp4"):
                lp = PROMO_DIR / "dist" / launch_mp4
                if lp.is_file():
                    self.assertGreater(lp.stat().st_size, 1_000_000)

            for v_name, sample_ts, exp_sil in (
                ("open_koma_keynote_16x9_en.mp4", (2.2, 9.6, 16.5, 23.2, 27.4, 32.8, 37.8, 41.8, 46.0, 48.0), [45.80, 46.20]),
                ("open_koma_keynote_16x9_zh.mp4", (2.2, 9.6, 16.5, 23.2, 27.4, 32.8, 37.8, 41.8, 46.0, 48.0), [45.80, 46.20]),
            ):
                am = mv["videos"][v_name]["audio_metrics"]
                self.assertEqual(am["silence_window_s"], exp_sil)
                self.assertLessEqual(float(am["silence_peak_dbfs"]), -55.0)
                self.assertLessEqual(float(am["peak_dbfs"]), -0.5)
                self.assertEqual(float(am["clip_ratio"]), 0.0)
                vp = PROMO_DIR / "dist" / v_name
                if vp.is_file():
                    cap = cv2.VideoCapture(str(vp))
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
                    for ts in sample_ts:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
                        ok, bgr = cap.read()
                        self.assertTrue(ok, f"Failed reading frame at {ts}s from {v_name}")
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        bmr, luma = _border_stats(rgb)
                        self.assertLessEqual(bmr, 4.0, f"Blue-dominant border at {ts}s in {v_name}: B-R={bmr:.2f}")
                        self.assertLessEqual(luma, 30.0, f"Non-obsidian border at {ts}s in {v_name}: luma={luma:.2f}")
                    cap.release()

    def test_hygiene_zero_leaks_and_anti_slop(self) -> None:
        files = _iter_promo_text_files()
        self.assertGreaterEqual(len(files), 12)
        for path in files:
            raw_bytes = path.read_bytes()
            self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"), f"BOM found in {path.name}")
            self.assertNotIn(b"\r", raw_bytes, f"CR/CRLF found in {path.name}")
            text = raw_bytes.decode("utf-8")

            self.assertIsNone(_HOME_LITERAL_RE.search(text), f"User-home path literal in {path.name}")
            self.assertIsNone(_PHONE_RE.search(text), f"Phone-like number in {path.name}")
            self.assertIsNone(_EMAIL_RE.search(text), f"Email-like string in {path.name}")

            # SHA-256 digest sweep for private/internal tokens
            low = text.lower()
            for length, digests in _FORBIDDEN_DIGESTS_BY_LEN.items():
                if len(low) < length:
                    continue
                for i in range(len(low) - length + 1):
                    h = hashlib.sha256(low[i : i + length].encode("utf-8")).hexdigest()
                    self.assertNotIn(h, digests, f"Forbidden private token digest hit in {path.name}")

            # Anti-slop scan across all copy/JSON/SRT/HTML/JS files (skipping this test's own blacklist)
            if path.suffix.lower() in {".json", ".srt", ".md", ".html", ".js"}:
                for term in _SLOP_TERMS:
                    self.assertNotIn(term.lower(), low, f"AI-slop term '{term}' in {path.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
