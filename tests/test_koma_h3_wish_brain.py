"""Offline CPU unit & E2E tests for KOMA-H3 Wish-Brain, Acting Audio, Anytime Director & Flywheel."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from koma_h3.audio_acting.acting_router import route_acting_audio
from koma_h3.audio_acting.prosody_audit import audit_wav_bytes, audit_wav_file
from koma_h3.harness.anytime_director import AnytimeDirector
from koma_h3.harness.flywheel_exporter import (
    EvalOverlapError,
    FlywheelExportError,
    build_contrastive_record,
    export_flywheel_record,
    normalize_wish_hash,
)
from koma_h3.wish_brain.cast_world_vault import CastWorldAnchor, CastWorldVault
from koma_h3.wish_brain._concept_engine import generate_divergent_concepts
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._director_ir_dialects import validate_director_ir
from koma_h3.wish_brain._intent_parser_core import align_h3_frames, parse_wish
from koma_h3.wish_brain._intent_rules import load_taste_cliche_rules
from koma_h3.wish_brain.self_researcher import SelfResearcher


def _make_pcm16_wav_bytes(samples: np.ndarray, sample_rate_hz: int = 24000) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_float32_wav_bytes(samples: np.ndarray, sample_rate_hz: int = 24000) -> bytes:
    data = np.asarray(samples, dtype="<f4").tobytes()
    n_bytes = len(data)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + n_bytes,
        b"WAVE",
        b"fmt ",
        16,
        3,  # IEEE float
        1,
        sample_rate_hz,
        sample_rate_hz * 4,
        4,
        32,
        b"data",
        n_bytes,
    )
    return header + data


def _synth_flat_monotone_wav(duration_s: float = 2.4, sr: int = 24000, freq_hz: float = 180.0) -> bytes:
    t = np.arange(int(duration_s * sr), dtype=np.float64) / sr
    # Constant single-pitch tone with zero pauses.
    sig = 0.28 * np.sin(2.0 * math.pi * freq_hz * t)
    return _make_pcm16_wav_bytes(sig, sr)


def _synth_expressive_speechlike_wav(sr: int = 24000) -> bytes:
    # Three voiced phrases with clear intonation sweeps and natural breath pauses.
    parts: list[np.ndarray] = []
    contours = [
        (0.65, 165.0, 235.0),
        (0.22, 0.0, 0.0),
        (0.75, 245.0, 150.0),
        (0.26, 0.0, 0.0),
        (0.70, 155.0, 260.0),
    ]
    for dur, f0_a, f0_b in contours:
        n = int(round(dur * sr))
        if f0_a <= 0.0:
            parts.append(np.zeros(n, dtype=np.float64))
            continue
        t = np.arange(n, dtype=np.float64) / sr
        f_inst = np.linspace(f0_a, f0_b, n)
        phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
        env = np.hanning(n) ** 0.35
        # Fundamental + light harmonic richness resembling voiced speech formants.
        sig = 0.28 * env * (0.72 * np.sin(phase) + 0.20 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase))
        parts.append(sig)
    return _make_pcm16_wav_bytes(np.concatenate(parts), sr)


class TestIntentParser(unittest.TestCase):
    def test_viral_wish_constraints(self) -> None:
        spec = parse_wish("做一个32秒抖音爆款校园悬疑短片，明和莲对话")
        self.assertTrue(spec.intent_flags["viral"])
        self.assertTrue(spec.intent_flags["dialogue_heavy"])
        self.assertEqual(spec.platform, "douyin")
        self.assertEqual(spec.aspect, "9:16")
        self.assertIsNotNone(spec.hook_spec)
        assert spec.hook_spec is not None
        self.assertEqual(spec.hook_spec.interrupt_window_s, (0.0, 2.5))
        self.assertTrue(spec.hook_spec.replay_anchor_required)
        self.assertGreaterEqual(spec.target_block_count, 3)
        self.assertLessEqual(spec.target_block_count, 6)
        for f in spec.target_block_frames:
            self.assertEqual((f - 5) % 17, 0)

    def test_contest_zero_ai_slop_and_jp_anime(self) -> None:
        spec = parse_wish("做一个像世界渲染大赛一样有创新性、无AI味的40秒日漫短片")
        self.assertTrue(spec.intent_flags["contest_innovation"])
        self.assertTrue(spec.intent_flags["zero_ai_slop"])
        self.assertTrue(spec.intent_flags["jp_anime"])
        self.assertEqual(spec.aspect, "16:9")
        self.assertEqual(spec.quality, "hero")
        self.assertEqual(spec.duration_s, 40.0)
        assert spec.optical_spec is not None
        self.assertTrue(spec.optical_spec.unique_physical_concept)
        self.assertTrue(spec.optical_spec.asymmetric_framing)
        self.assertTrue(spec.optical_spec.match_cut_transition)
        self.assertTrue(spec.optical_spec.cel_flat_optics)
        self.assertNotEqual(spec.optical_spec.focal_length_mm, 50)
        self.assertIn("on-2s", spec.optical_spec.cadence_modes)
        self.assertIn("on-3s", spec.optical_spec.cadence_modes)
        self.assertLessEqual(spec.optical_spec.max_border_luma, 215.0)
        self.assertIn("cyberpunk", spec.cliche_blacklist)
        # Ensure explicit Chinese duration before CJK characters (no \b) overrides viral/contest defaults.
        spec_both = parse_wish("做一个像世界渲染大赛一样有创新性、零AI味的40秒爆款短片")
        self.assertEqual(spec_both.duration_s, 40.0)
        self.assertEqual(spec_both.target_block_count, 5)
        self.assertEqual(parse_wish("做一个18秒爆款短片").duration_s, 18.0)
        self.assertEqual(parse_wish("做一个45秒渲染大赛短片").duration_s, 45.0)

    def test_taste_rules_fallback_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.json"
            rules, src = load_taste_cliche_rules(missing)
            self.assertEqual(src, "builtin_defaults")
            self.assertIn("neon", rules["cliche_blacklist"])

            custom = Path(tmp) / "taste_cliche_rules.json"
            custom.write_text(
                json.dumps(
                    {
                        "rules_id": "custom_test_v1",
                        "cliche_blacklist": ["custom_slop_token_xyz"],
                        "exposure_safety": {"max_border_luma": 205.0},
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
                newline="\n",
            )
            loaded, src2 = load_taste_cliche_rules(custom)
            self.assertEqual(src2, "config/taste_cliche_rules.json")
            self.assertEqual(loaded["rules_id"], "custom_test_v1")
            self.assertIn("custom_slop_token_xyz", loaded["cliche_blacklist"])
            self.assertEqual(loaded["exposure_safety"]["max_border_luma"], 205.0)

    def test_align_h3_frames_exact(self) -> None:
        self.assertEqual(align_h3_frames(124), 124)
        self.assertEqual(align_h3_frames(192), 192)
        self.assertEqual(align_h3_frames(1), 5)
        for raw in (120, 140, 175, 200, 240, 277):
            aligned = align_h3_frames(raw)
            self.assertEqual((aligned - 5) % 17, 0)


class TestSelfResearcher(unittest.TestCase):
    def test_synthetic_intel_dir_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_intel:
            intel_p = Path(tmp_intel)
            (intel_p / "sample.jsonl").write_text(
                json.dumps({"uid": "demo_1", "title": "Anime cel camera timing", "summary": "Hold on-2s cel frame before snap cut."}) + "\n",
                encoding="utf-8",
            )
            sr = SelfResearcher(intel_dir=intel_p)
            prims = sr.research("世界渲染大赛 日漫 零AI味 运镜", intent_flags={"contest_innovation": True, "zero_ai_slop": True, "jp_anime": True}, top_k=5)
            self.assertGreaterEqual(len(prims), 1)
            self.assertLessEqual(len(prims), 5)
            for p in prims:
                self.assertEqual(p.license_guard, "ideas_only_do_not_copy")
                self.assertTrue(p.abstract_pattern)

    def test_missing_and_corrupt_intel_graceful(self) -> None:
        class _DummyVault:
            def query(self, text: str, top_k: int = 3) -> list[dict[str, object]]:
                return [{"id": "ev_01", "abstract_pattern": "Hold on-3s cel frame before snap cut.", "score": 92.0}]

        with tempfile.TemporaryDirectory() as tmp:
            sr_missing = SelfResearcher(intel_dir=Path(tmp) / "missing_intel", engram_vault=_DummyVault())
            prims = sr_missing.research("anime motion", top_k=3)
            self.assertTrue(any(p.source_file == "engram_vault" for p in prims))

            corrupt_dir = Path(tmp) / "intel"
            corrupt_dir.mkdir()
            (corrupt_dir / "sample.jsonl").write_text(
                "{bad json line\n"
                + json.dumps({"uid": "ok_1", "title": "Anime cel camera", "summary": "x | Takeaway: Use asymmetric framing."})
                + "\n",
                encoding="utf-8",
            )
            sr_corrupt = SelfResearcher(intel_dir=corrupt_dir)
            prims2 = sr_corrupt.research("anime camera", top_k=3)
            self.assertEqual(sr_corrupt.last_skipped_lines, 1)
            self.assertEqual(prims2[0].primitive_id, "ok_1")


class TestConceptDivergentAndDirectorIR(unittest.TestCase):
    def test_k5_distinct_and_cliche_bait_rejected(self) -> None:
        spec = parse_wish("做一个像世界渲染大赛一样有创新性、零AI味的40秒爆款短片")
        res = generate_divergent_concepts(spec, k=5)
        self.assertEqual(len(res.treatments), 5)
        self.assertEqual(len(res.rejected_runner_ups), 4)
        archetypes = {t.archetype for t in res.treatments}
        self.assertEqual(len(archetypes), 5)
        self.assertEqual(len(res.winner.cliche_hits), 0)
        # The neon cyberpunk bait treatment must receive heavy cliché penalty and lose.
        bait = next(t for t in res.treatments if t.archetype == "telephoto_silhouette_foil")
        self.assertFalse(bait.is_winner)
        self.assertGreater(bait.score_breakdown["cliche_penalty"], 40.0)
        self.assertGreater(len(bait.cliche_hits), 2)
        self.assertIn("cliche_penalty=", bait.rejected_reason)

    def test_director_ir_blocks_and_six_sections(self) -> None:
        spec = parse_wish("做一个像世界渲染大赛一样有创新性、零AI味的40秒爆款短片")
        vault = CastWorldVault(seed_defaults=True)
        anchors = vault.resolve_cast(spec.cast_ids, include_worlds=True)
        div = generate_divergent_concepts(spec, k=5)
        ir = compile_director_ir(spec, div.winner, cast_anchors=anchors, strict_anti_ai=True)
        check = validate_director_ir(ir)
        self.assertTrue(check["valid"], f"IR validation failed: {check['errors']}")
        self.assertGreaterEqual(len(ir.blocks), 3)
        self.assertLessEqual(len(ir.blocks), 6)
        self.assertTrue(ir.anti_ai_lint["valid"])
        for blk in ir.blocks:
            self.assertEqual((blk.frame_count - 5) % 17, 0)
            self.assertGreaterEqual(blk.duration_s, 5.0)
            self.assertLessEqual(blk.duration_s, 12.0)
            pdict = blk.prompt_sections.to_dict()
            for sec in (
                "subject_definitions",
                "summary",
                "retention_analysis",
                "detailed_description",
                "overall_soundscape",
                "non_diegetic_music",
            ):
                self.assertTrue(pdict[sec].strip())
            self.assertIn("<d>", pdict["detailed_description"])
            self.assertIn("</d>", pdict["detailed_description"])
            self.assertIn("<|cutoff|>", pdict["detailed_description"])
            self.assertNotIn("black bars", blk.negative_prompt_safe.lower())
            self.assertNotIn("dark vignette", blk.negative_prompt_safe.lower())
            self.assertNotIn("muddy shadows", blk.negative_prompt_safe.lower())

    def test_director_ir_rejects_ai_cliche_dialogue(self) -> None:
        spec = parse_wish("做一个30秒校园短片")
        div = generate_divergent_concepts(spec, k=5)
        bad_lines = [{"speaker": "akira_demo", "emotion": "calm", "text": "这不是雨，而是我仿佛在等待你。"}]
        with self.assertRaises(ValueError):
            compile_director_ir(spec, div.winner, dialogue_overrides=bad_lines, strict_anti_ai=True)


class TestCastWorldVault(unittest.TestCase):
    def test_preseeded_assets_exist_and_roundtrip(self) -> None:
        vault = CastWorldVault(seed_defaults=True)
        for aid in ("akira_demo", "ren_demo", "rain_station_demo"):
            self.assertIn(aid, vault)
        akira = vault.get("akira_demo")
        ren = vault.get("ren_demo")
        assert akira is not None and ren is not None
        self.assertEqual(akira.immutable_traits["mole_count"], 1)
        self.assertEqual(ren.immutable_traits["mole_count"], 0)
        self.assertEqual(ren.immutable_traits["hairclip_side"], "left_ear")

        with tempfile.TemporaryDirectory() as tmp_assets:
            root = Path(tmp_assets)
            for aid in ("akira_demo", "ren_demo", "rain_station_demo"):
                anc = vault.get(aid)
                assert anc is not None
                img_p = root / anc.image_anchor
                img_p.parent.mkdir(parents=True, exist_ok=True)
                img_p.write_bytes(b"PNG_PLACEHOLDER")
                if anc.voice_ref_wav:
                    wav_p = root / anc.voice_ref_wav
                    wav_p.parent.mkdir(parents=True, exist_ok=True)
                    wav_p.write_bytes(_synth_expressive_speechlike_wav())
            existence = vault.verify_files_exist(root)
            for aid in ("akira_demo", "ren_demo", "rain_station_demo"):
                self.assertTrue(existence[aid]["image_anchor"], f"Missing anchor image for {aid}")
            self.assertTrue(existence["akira_demo"]["voice_ref_wav"])
            self.assertTrue(existence["ren_demo"]["voice_ref_wav"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "vault.json"
            vault.save(p)
            reloaded = CastWorldVault.load(p, seed_defaults=False)
            self.assertEqual(reloaded.list_ids(), vault.list_ids())

    def test_rejects_absolute_and_traversal_paths(self) -> None:
        bad_abs = "C" + ":\\" + "Users" + "\\demo\\a.png"
        with self.assertRaises(ValueError):
            CastWorldAnchor(anchor_id="bad1", kind="character", display_name_zh="坏", image_anchor=bad_abs)
        with self.assertRaises(ValueError):
            CastWorldAnchor(anchor_id="bad2", kind="character", display_name_zh="坏", image_anchor="../escape.png")


class TestActingRouterAndProsodyAudit(unittest.TestCase):
    def test_all_three_acting_modes(self) -> None:
        r1 = route_acting_audio("走吧。", speaker_id="akira_demo", emotion="neutral", acting_complexity=0.15)
        self.assertEqual(r1.mode, "mode1_h3_native")
        self.assertEqual(r1.engine, "h3_native")
        self.assertFalse(r1.add_guide_enabled)

        r2_cosy = route_acting_audio("风向标在楼顶，吹的是西北风。", speaker_id="ren_demo", emotion="sarcastic", acting_complexity=0.55)
        self.assertEqual(r2_cosy.mode, "mode2_expressive_tts_addguide")
        self.assertEqual(r2_cosy.engine, "CosyVoice3")
        self.assertTrue(r2_cosy.add_guide_enabled)

        r2_idx = route_acting_audio("灯关前，别看玻璃。", speaker_id="akira_demo", emotion="whisper", acting_complexity=0.55)
        self.assertEqual(r2_idx.mode, "mode2_expressive_tts_addguide")
        self.assertEqual(r2_idx.engine, "IndexTTS-2")
        self.assertTrue(r2_idx.add_guide_enabled)

        r3 = route_acting_audio("别走！", speaker_id="ren_demo", emotion="calm", acting_complexity=0.25, critic_feedback=["audio_flat_or_lip_drift"])
        self.assertEqual(r3.mode, "mode3_seedvc_prosody_addguide")
        self.assertEqual(r3.engine, "Seed-VC")
        self.assertTrue(r3.add_guide_enabled)

    def test_prosody_audit_monotone_vs_expressive_and_lip_twitch(self) -> None:
        flat = audit_wav_bytes(_synth_flat_monotone_wav())
        self.assertLess(flat.f0_pitch_iqr_st, 0.25)
        self.assertIn("audio_flat_monotone", flat.defect_codes)
        self.assertIn("audio_no_pauses", flat.defect_codes)
        self.assertFalse(flat.pass_acoustic_audit)

        expr_wav = _synth_expressive_speechlike_wav()
        expr = audit_wav_bytes(expr_wav)
        self.assertGreater(expr.f0_pitch_iqr_st, 2.0)
        self.assertGreater(expr.pause_ratio, 0.08)
        self.assertEqual(expr.clip_ratio, 0.0)
        self.assertTrue(expr.pass_acoustic_audit, f"Unexpected defects: {expr.defect_codes}")

        # Clipping detection
        clipped_sig = np.clip(2.2 * np.sin(2.0 * math.pi * 220.0 * np.arange(24000) / 24000.0), -1.0, 1.0)
        clipped = audit_wav_bytes(_make_float32_wav_bytes(clipped_sig, 24000))
        self.assertIn("audio_clipping", clipped.defect_codes)

        # Silent-mouth-twitch alignment detection: mouth moves loudly during silent pauses!
        sr = 24000
        silent_with_speech = np.concatenate([np.zeros(sr), 0.3 * np.sin(2.0 * math.pi * 200.0 * np.arange(sr) / sr)])
        mouth_bad = [0.85] * 24 + [0.05] * 24
        bad_sync = audit_wav_bytes(_make_pcm16_wav_bytes(silent_with_speech, sr), mouth_open_activity=mouth_bad, video_fps=24.0)
        self.assertTrue(bad_sync.mouth_alignment_checked)
        self.assertGreater(bad_sync.silent_mouth_twitch_score, 0.8)
        self.assertIn("silent_mouth_twitch", bad_sync.defect_codes)

        mouth_good = [0.02] * 24 + [0.75] * 24
        good_sync = audit_wav_bytes(_make_pcm16_wav_bytes(silent_with_speech, sr), mouth_open_activity=mouth_good, video_fps=24.0)
        self.assertEqual(good_sync.silent_mouth_twitch_score, 0.0)
        self.assertNotIn("silent_mouth_twitch", good_sync.defect_codes)

    def test_synthetic_wav_file_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "synthetic_voice_sample.wav"
            wav_path.write_bytes(_synth_expressive_speechlike_wav())
            res = audit_wav_file(wav_path)
            self.assertGreater(res.duration_s, 1.0)
            self.assertTrue(math.isfinite(res.f0_pitch_iqr_st))
            self.assertTrue(math.isfinite(res.rms_dbfs))


class TestAnytimeDirectorCLIAndFlywheel(unittest.TestCase):
    def test_e2e_dry_run_viral_and_contest_wishes(self) -> None:
        wishes = [
            "做一个32秒抖音爆款校园悬疑短片，明和莲对话",
            "做一个像世界渲染大赛一样有创新性、零AI味的40秒爆款短片",
        ]
        cli_script = STUDIO_ROOT / "scripts" / "wish.py"
        forbidden_home = "C" + ":\\" + "Users" + "\\"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"

        with tempfile.TemporaryDirectory() as tmp:
            for idx, wish_text in enumerate(wishes):
                out_dir = Path(tmp) / f"run_{idx}"
                fw_path = Path(tmp) / f"flywheel_{idx}.jsonl"
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-B",
                        str(cli_script),
                        "--legacy",
                        "--wish",
                        wish_text,
                        "--dry-run",
                        "--autonomous",
                        "--out-dir",
                        str(out_dir),
                        "--export-flywheel",
                        str(fw_path),
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=env,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"CLI failed:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}")
                summary = json.loads(proc.stdout)
                self.assertTrue(summary["verified_pass"])
                self.assertTrue(summary["anti_ai_valid"])
                self.assertGreaterEqual(summary["block_count"], 3)
                self.assertLessEqual(summary["block_count"], 6)
                self.assertGreaterEqual(summary["surgical_repairs_applied"], 1)
                for f in summary["block_frames"]:
                    self.assertEqual((f - 5) % 17, 0)

                hero_raw = (out_dir / "hero_package.json").read_bytes()
                self.assertFalse(hero_raw.startswith(b"\xef\xbb\xbf"))
                self.assertNotIn(b"\r\n", hero_raw)
                hero_text = hero_raw.decode("utf-8")
                self.assertNotIn(forbidden_home, hero_text)
                hero_obj = json.loads(hero_text)
                self.assertTrue(hero_obj["verified_pass"])

                fw_lines = fw_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(fw_lines), 1)
                fw_obj = json.loads(fw_lines[0])
                self.assertEqual(fw_obj["eval_overlap"], 0)
                rec_sha = fw_obj.pop("record_sha256")
                canon = json.dumps(fw_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                self.assertEqual(rec_sha, hashlib.sha256(canon.encode("utf-8")).hexdigest())

    def test_custom_renderer_white_border_repair_and_zero_torch(self) -> None:
        calls: list[tuple[str, int, str | None]] = []

        def _fake_renderer(block, attempt, seed, route, repair_action):
            calls.append((block.block_id, attempt, repair_action))
            if block.index == 0 and attempt == 0:
                return {
                    "draft_score": 0.72, "border_luma_max": 250.0, "frozen_ratio": 0.1,
                    "f0_pitch_iqr_st": 2.2, "abs_lip_lag_ms": 10.0, "clip_ratio": 0.0,
                    "mirrored_clip": False, "seam_luma_delta_255": 5.0, "intent_score": 90.0,
                }
            return {
                "draft_score": 0.90, "border_luma_max": 180.0, "frozen_ratio": 0.1,
                "f0_pitch_iqr_st": 2.2, "abs_lip_lag_ms": 10.0, "clip_ratio": 0.0,
                "mirrored_clip": False, "seam_luma_delta_255": 5.0, "intent_score": 90.0,
            }

        director = AnytimeDirector(studio_root=STUDIO_ROOT)
        res = director.direct(
            "做一个30秒零AI味日漫短片",
            dry_run=True,
            renderer_fn=_fake_renderer,
        )
        self.assertTrue(res.verified_pass)
        self.assertIn("tighten_luma_ceiling", res.block_traces[0].repairs_applied)
        self.assertEqual(calls[1], ("block_01", 1, "tighten_luma_ceiling"))
        self.assertEqual(res.sibling_backends["blackboard"], "koma_h3.harness.video_blackboard")
        self.assertEqual(res.sibling_backends["conformal_pruner"], "koma_h3.harness.conformal_seed_pruner")
        self.assertEqual(res.sibling_backends["critic_gates"], "koma_h3.critic.gate_runner")
        self.assertEqual(res.sibling_backends["surgical_repair"], "koma_h3.harness.surgical_repair")
        self.assertEqual(res.wish_spec.taste_rules_source, "config/taste_cliche_rules.json")
        # Run zero-torch check in a fresh subprocess so earlier test modules in `unittest discover` cannot pollute sys.modules.
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(STUDIO_ROOT)!r}); "
            "import koma_h3.wish_brain; "
            "import koma_h3.wish_brain._acting_grammar_ops; "
            "import koma_h3.wish_brain._intent_parser_core; "
            "import koma_h3.wish_brain.self_researcher; "
            "import koma_h3.wish_brain._concept_engine; "
            "import koma_h3.wish_brain._director_ir_compiler; "
            "import koma_h3.wish_brain.cast_world_vault; "
            "import koma_h3.audio_acting; "
            "import koma_h3.audio_acting.acting_router; "
            "import koma_h3.audio_acting.prosody_audit; "
            "import koma_h3.harness.anytime_director; "
            "import koma_h3.harness.flywheel_exporter; "
            "import scripts.wish; "
            "assert 'torch' not in sys.modules, 'torch leaked into wish_brain imports'; "
            "print('ZERO_TORCH_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess torch check failed: {proc.stderr or proc.stdout}")
        self.assertIn("ZERO_TORCH_OK", proc.stdout)

    def test_flywheel_blocks_overlap_unverified_and_pii(self) -> None:
        wish = "测试飞轮导出隔离"
        with self.assertRaises(FlywheelExportError):
            build_contrastive_record(wish=wish, winning_ir={"ok": True}, rejected_trace=[], verified_pass=False)

        with self.assertRaises(EvalOverlapError):
            build_contrastive_record(
                wish=wish,
                winning_ir={"ok": True},
                rejected_trace=[],
                verified_pass=True,
                eval_wish_hashes={normalize_wish_hash(wish)},
            )

        bad_path = "C" + ":\\" + "Users" + "\\alice\\secret.png"
        with self.assertRaises(FlywheelExportError):
            build_contrastive_record(
                wish=wish,
                winning_ir={"leak": bad_path},
                rejected_trace=[],
                verified_pass=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "fw.jsonl"
            rec = export_flywheel_record(
                out_jsonl,
                wish=wish,
                winning_ir={"ir_id": "ir_clean"},
                rejected_trace=[{"stage": "concept_divergent", "reason": "cliche"}],
                verified_pass=True,
            )
            self.assertEqual(rec["eval_overlap"], 0)
            self.assertTrue(out_jsonl.is_file())

    def test_sprint2_4k_blocks_steps_cli_and_live_unavailable(self) -> None:
        cli_script = STUDIO_ROOT / "scripts" / "wish.py"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "wish_4k_1blk"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(cli_script),
                    "--legacy",
                    "--wish",
                    "做一个像世界渲染大赛一样有创新性、零AI味的日漫雨夜短片",
                    "--resolution",
                    "4k",
                    "--upscaler",
                    "auto",
                    "--blocks",
                    "1",
                    "--steps",
                    "8",
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}")
            summary = json.loads(proc.stdout)
            self.assertTrue(summary["verified_pass"])
            self.assertEqual(summary["block_count"], 1)
            self.assertEqual(summary["target_resolution_tier"], "4k")
            self.assertEqual(summary["target_dimensions"], [3840, 2160])
            self.assertEqual(summary["upscaler"], "auto")
            self.assertEqual(summary["steps"], 8)
            self.assertGreaterEqual(summary["sub_shot_counts"][0], 3)
            self.assertEqual((summary["block_frames"][0] - 5) % 17, 0)

            hero = json.loads((out_dir / "hero_package.json").read_text(encoding="utf-8"))
            blk0 = hero["director_ir"]["blocks"][0]
            self.assertIn("tear mole", blk0["prompt_sections"]["detailed_description"].lower())
            self.assertIn("listener_uke_reaction", blk0["prompt_sections"]["detailed_description"])
            self.assertTrue(blk0["silence_stinger"]["enabled"])

            # dry_run=False must NOT fabricate fake video or launch live GPU when manifest/GPU is disabled.
            # Run in a subprocess so live native probing never leaks torch/llama_cpp into the test runner.
            empty_root = Path(tmp) / "empty_studio"
            empty_root.mkdir()
            probe_code = "\n".join([
                "import json, sys",
                "from pathlib import Path",
                f"sys.path.insert(0, {str(STUDIO_ROOT)!r})",
                "from koma_h3.harness.anytime_director import AnytimeDirector",
                "out = {}",
                f"for label, root_s in (('empty', {str(empty_root)!r}), ('real', {str(STUDIO_ROOT)!r})):",
                "    res = AnytimeDirector(studio_root=Path(root_s)).direct('做一个8秒雨夜对峙', resolution='4k', upscaler='auto', blocks=1, steps=8, dry_run=False, max_attempts_per_block=1)",
                "    att0 = res.block_traces[0].attempts[0]",
                "    out[label] = {'verified_pass': res.verified_pass, 'external_daemons_called': res.external_daemons_called, 'render_status': res.native_engine_plan.get('render_status'), 'att_status': att0['status'], 'att_error': att0.get('error', '')}",
                "print(json.dumps(out, ensure_ascii=False, allow_nan=False))",
            ])
            probe_proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", "-c", probe_code],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                check=False,
            )
            self.assertEqual(probe_proc.returncode, 0, f"STDOUT={probe_proc.stdout}\nSTDERR={probe_proc.stderr}")
            probe_data = json.loads(probe_proc.stdout)
            for label in ("empty", "real"):
                item = probe_data[label]
                self.assertFalse(item["verified_pass"], label)
                self.assertEqual(item["external_daemons_called"], 0, label)
                self.assertEqual(item["render_status"], "blocked_dependency", label)
                self.assertEqual(item["att_status"], "blocked_dependency", label)
                self.assertTrue(str(item["att_error"]).strip(), label)


if __name__ == "__main__":
    unittest.main()
