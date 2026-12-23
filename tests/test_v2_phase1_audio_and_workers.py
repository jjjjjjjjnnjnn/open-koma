"""Phase 1 tests for workers, executors, canonical audio spine, VB-19 & VB-20 fixes.

Pure CPU + NumPy; zero heavy ML imports, zero downloads, zero inline `-c` workers.
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3 import audio_acting
from koma_h3._compat import io_utils
from koma_h3._workers import VALID_WORKER_MODULES, build_worker_command
from koma_h3.audio_acting import (
    ACOUSTIC_PRESETS,
    ACTING_BUCKET_PROFILES,
    ActingBucket,
    DEFAULT_ACOUSTIC_PRESET,
    H3_BOUNDARY_SAMPLE_RATE_HZ,
    MASTER_SAMPLE_RATE_HZ,
    SPEAKER_COSINE_ADVISORY_ONLY,
    VoiceCastSpec,
    audit_dramatic_arc_contrast,
    build_casting_variants,
    classify_emotion_bucket,
    compile_per_line_acting_directive,
    emotion_to_prosody_targets,
    resample_to_h3_boundary,
    resample_to_master_rate,
    resolve_emotion_spec,
    route_acting_audio,
    score_voice_take_against_anime_gt,
    trim_leading_breath_artifact,
)
from koma_h3.audio_acting import (
    adr_dsp,
    adr_remux,
    audio_common,
    emotion_taxonomy,
    scene_acoustic_mixer,
    stem_beds,
    voice_bible,
    voice_caster,
    voice_designer,
)
from koma_h3.core import paths as core_paths
from koma_h3.critic.thresholds import (
    CANONICAL_MAX_CLIP_RATIO,
    CANONICAL_MIN_F0_PITCH_IQR_ST,
    CANONICAL_TRUE_PEAK_CEILING_DBTP,
)
from koma_h3.runtime import executors, native_executors


def _write_pcm16(path: Path, samples: np.ndarray, sr: int) -> Path:
    arr = np.asarray(samples, dtype=np.float64)
    ch = 1 if arr.ndim == 1 else arr.shape[1]
    pcm = np.round(np.clip(arr, -0.999, 0.999) * 32766.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return path


def _synth_voiced_syllables(
    f0_hz: float,
    *,
    sr: int = 24000,
    syllables: int = 6,
    syllable_s: float = 0.16,
    gap_s: float = 0.04,
    amp: float = 0.25,
    vibrato_st: float = 2.0,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    phase = 0.0
    for idx in range(max(1, syllables)):
        n = max(16, int(round(sr * syllable_s)))
        shift_st = vibrato_st * math.sin(2.0 * math.pi * (idx / max(1.0, float(syllables) - 0.5)))
        freq = f0_hz * (2.0 ** (shift_st / 12.0))
        ph = phase + 2.0 * math.pi * np.cumsum(np.full(n, freq, dtype=np.float64)) / float(sr)
        phase = float(ph[-1])
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 0.7
        chunks.append(amp * env * (0.68 * np.sin(ph) + 0.20 * np.sin(2.0 * ph) + 0.08 * np.sin(3.0 * ph)))
        if idx < syllables - 1 and gap_s > 0.0:
            chunks.append(np.zeros(max(1, int(round(sr * gap_s))), dtype=np.float64))
    chunks.append(np.zeros(int(round(sr * 0.12)), dtype=np.float64))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _synth_shh_fricative(sr: int, dur_ms: float = 160.0, amp: float = 0.16) -> np.ndarray:
    """Synthesize a band-concentrated sibilant ('嘘——') in 2.2-5.0 kHz without scipy."""
    rng = np.random.default_rng(7)
    n = max(64, int(round(sr * dur_ms / 1000.0)))
    raw = rng.standard_normal(n)
    spec = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    mask = (freqs >= 2200.0) & (freqs <= 5000.0)
    filtered = np.fft.irfft(spec * mask, n=n)
    peak = max(1e-6, float(np.max(np.abs(filtered))))
    env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 0.4
    return (amp * (filtered / peak) * env).astype(np.float32)


def _owned_python_files() -> list[Path]:
    files: list[Path] = []
    for rel_dir in ("koma_h3/_workers", "koma_h3/runtime/executors", "koma_h3/audio_acting"):
        files.extend(sorted((REPO_ROOT / rel_dir).glob("*.py")))
    files.append(REPO_ROOT / "koma_h3/runtime/native_executors.py")
    files.append(REPO_ROOT / "koma_h3/_compat/io_utils.py")
    return files


class TestPhase1WorkersAndAudioSpine(unittest.TestCase):
    def test_zero_inline_workers_and_module_command_builder(self) -> None:
        self.assertEqual(VALID_WORKER_MODULES, ("tts_worker", "voxcpm2_worker", "upscale_worker"))
        cmd = build_worker_command("python", "tts_worker", "job.json")
        self.assertEqual(cmd, ["python", "-X", "utf8", "-B", "-m", "koma_h3._workers.tts_worker", "job.json"])
        self.assertNotIn("-c", cmd)
        with self.assertRaises(ValueError):
            build_worker_command("python", "nonexistent_worker", "job.json")

        for path in _owned_python_files():
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("_WORKER_TRIM_BREATH_SRC", text, str(path))
            self.assertNotIn("_TTS_WORKER_CODE", text, str(path))
            self.assertNotIn("_VOXCPM2_WORKER_CODE", text, str(path))
            self.assertNotIn("_UPSCALE_WORKER_CODE", text, str(path))
            self.assertNotIn("_positive_voice_instruct", text, str(path))
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
                    self.assertFalse(
                        any(isinstance(v, ast.Constant) and v.value is False for v in node.values),
                        f"Dead boolean-false `and` guard in {path}:{node.lineno}",
                    )

    def test_master_sample_rate_and_h3_boundary_resampler(self) -> None:
        self.assertEqual(MASTER_SAMPLE_RATE_HZ, 48000)
        self.assertEqual(H3_BOUNDARY_SAMPLE_RATE_HZ, 32000)
        self.assertEqual(audio_common.MASTER_SAMPLE_RATE_HZ, 48000)

        t = np.arange(4800, dtype=np.float64) / 48000.0
        tone = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
        h3_arr, h3_sr = resample_to_h3_boundary(tone, 48000)
        self.assertEqual(h3_sr, 32000)
        self.assertAlmostEqual(h3_arr.size, 3200, delta=4)
        back_arr, back_sr = resample_to_master_rate(h3_arr, h3_sr)
        self.assertEqual(back_sr, 48000)
        self.assertAlmostEqual(back_arr.size, 4800, delta=4)

        dec = route_acting_audio("测试一下。", emotion="calm")
        self.assertEqual(dec.guide_directives["master_sample_rate_hz"], 48000)
        self.assertEqual(dec.guide_directives["target_sample_rate_hz"], 32000)
        self.assertEqual(dec.prosody_targets["max_clip_ratio"], CANONICAL_MAX_CLIP_RATIO)
        self.assertGreaterEqual(dec.prosody_targets["min_f0_pitch_iqr_st"], CANONICAL_MIN_F0_PITCH_IQR_ST)

    def test_emotion_taxonomy_covers_all_buckets_without_neutral_downgrade(self) -> None:
        self.assertEqual(len(ACTING_BUCKET_PROFILES), 12)
        for prof in ACTING_BUCKET_PROFILES:
            bucket = classify_emotion_bucket(prof.name, strict=True)
            self.assertEqual(bucket, prof.name, f"Bucket {prof.name} downgraded to {bucket}")
            self.assertIsInstance(ActingBucket(bucket), ActingBucket)
            spec = resolve_emotion_spec(prof.name)
            self.assertEqual(spec.bucket.value, prof.name)
            self.assertNotEqual(spec.name, "neutral")
            for alias in prof.aliases:
                resolved = classify_emotion_bucket(alias)
                self.assertIn(resolved, {p.name for p in ACTING_BUCKET_PROFILES})
                if alias != "neutral":
                    self.assertNotEqual(resolved, "neutral")
        for key in emotion_taxonomy.EMOTION_ARC_TARGETS:
            resolved = classify_emotion_bucket(key, strict=True)
            if key != "neutral":
                self.assertNotEqual(resolved, "neutral")
        targets = emotion_to_prosody_targets("angry_shout")
        self.assertEqual(targets["max_clip_ratio"], CANONICAL_MAX_CLIP_RATIO)
        self.assertGreater(targets["min_f0_pitch_iqr_st"], CANONICAL_MIN_F0_PITCH_IQR_ST)

    def test_fricative_safe_breath_trim_retains_shh_and_trims_inhale(self) -> None:
        sr = 24000
        voiced = _synth_voiced_syllables(230.0, sr=sr, syllables=5, syllable_s=0.14, gap_s=0.04)
        shh = _synth_shh_fricative(sr, dur_ms=160.0, amp=0.16)
        valley = np.zeros(int(round(sr * 0.050)), dtype=np.float32)
        shh_utterance = np.concatenate([shh, valley, voiced], axis=0)
        shh_out, shh_info = trim_leading_breath_artifact(shh_utterance, sr)
        orig_energy = float(np.sum(shh_utterance[: shh.size].astype(np.float64) ** 2))
        kept_energy = float(np.sum(shh_out[: min(shh.size, shh_out.size)].astype(np.float64) ** 2))
        retention = kept_energy / max(orig_energy, 1e-12)
        self.assertFalse(shh_info["trimmed"], shh_info)
        self.assertGreaterEqual(retention, 0.95, f"Fricative retention {retention:.3f} < 0.95")

        # Short high-pass inhale click burst separated by >= 30ms valley is still trimmed.
        rng = np.random.default_rng(42)
        raw = rng.standard_normal(int(round(sr * 0.080)))
        hp = np.diff(raw, prepend=0.0)
        hp = hp / max(1e-6, float(np.max(np.abs(hp))))
        inhale = (0.20 * hp * (np.sin(np.pi * np.linspace(0.0, 1.0, hp.size)) ** 0.5)).astype(np.float32)
        dirty = np.concatenate([np.zeros(int(0.01 * sr), dtype=np.float32), inhale, valley, voiced], axis=0)
        trimmed, trim_info = trim_leading_breath_artifact(dirty, sr)
        self.assertTrue(trim_info["trimmed"], trim_info)
        self.assertLess(trimmed.size, dirty.size)

    def test_vb19_no_watanare_male_hardcode_no_hiss_reward_and_cosine_advisory(self) -> None:
        self.assertFalse(hasattr(voice_caster, "WATANARE_VOCAL_GT_REF"))
        self.assertFalse(hasattr(audio_acting, "WATANARE_VOCAL_GT_REF"))
        self.assertTrue(SPEAKER_COSINE_ADVISORY_ONLY)

        female_cast = VoiceCastSpec(
            name="elder_queen",
            age_years=64,
            archetype="authoritative elder woman",
            pitch_register="warm alto",
            expected_f0_band_hz=(155.0, 235.0),
        )
        variants = build_casting_variants("先坐下吧，事情还没完。", female_cast, k=5)
        for v in variants:
            self.assertNotIn("高中男生", v.instruct_zh)
            self.assertNotIn("少年男声", v.instruct_zh)
            self.assertIn("64岁", v.instruct_zh)
            self.assertIn("老年女声", v.instruct_zh)

        # Excessive 4-10kHz metallic hiss must score LOWER than balanced clean speech.
        sr = 24000
        clean = _synth_voiced_syllables(185.0, sr=sr, syllables=6, syllable_s=0.18, gap_s=0.06, amp=0.28)
        rng = np.random.default_rng(13)
        hiss_only = rng.standard_normal(clean.size)
        spec = np.fft.rfft(hiss_only)
        freqs = np.fft.rfftfreq(clean.size, d=1.0 / float(sr))
        hiss_band = np.fft.irfft(spec * ((freqs >= 4500.0) & (freqs <= 9500.0)), n=clean.size)
        hiss_band = hiss_band / max(1e-6, float(np.max(np.abs(hiss_band))))
        hissy = (clean + 0.14 * hiss_band).astype(np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            clean_p = _write_pcm16(Path(tmp) / "clean.wav", clean, sr)
            hissy_p = _write_pcm16(Path(tmp) / "hissy.wav", hissy, sr)
            # Also add modest air to clean take so it lands inside balanced [0.008, 0.035] zone.
            clean_air_p = _write_pcm16(Path(tmp) / "clean_air.wav", clean + 0.03 * hiss_band, sr)
            sc_clean = score_voice_take_against_anime_gt(clean_air_p, female_cast, speaker_cosine=0.70)
            sc_hiss = score_voice_take_against_anime_gt(hissy_p, female_cast, speaker_cosine=0.95)
            self.assertTrue(sc_clean.speaker_cosine_advisory_only)
            self.assertFalse(sc_clean.speaker_cosine_hard_gate)
            self.assertTrue(sc_hiss.passed_hard_gates)  # cosine/hiss never sole hard gate
            self.assertGreater(sc_clean.breakdown["balanced_clarity"], sc_hiss.breakdown["balanced_clarity"])
            self.assertGreater(sc_clean.total_score, sc_hiss.total_score)
            self.assertNotIn("s_air", sc_clean.breakdown)
            _ = clean_p

    def test_vb20_zh_preserves_english_delivery_note_and_2of3_flat_monotony(self) -> None:
        bible = {
            "age_years": 25,
            "role_archetype": "detective",
            "gender_register": "neutral mid register",
            "timbre_texture": "warm clear voice",
        }
        directive = compile_per_line_acting_directive(
            bible,
            emotion="restrained_tension",
            delivery_note="softly amused pause before reveal",
            language="zh",
        )
        self.assertIn("softly amused pause before reveal", directive)

        # Two of three axes flat (rate flat, RMS flat, ONLY F0 shifted >= 2 st) MUST fail now!
        sr = 24000
        texts = ["等等看这盏灯怎么忽然亮了", "再等等看这扇门怎么忽然开了"]
        wavs_2of3 = [
            (_synth_voiced_syllables(180.0, sr=sr, syllables=len(texts[0]), syllable_s=0.14, gap_s=0.04, amp=0.22, vibrato_st=1.0), sr),
            (_synth_voiced_syllables(240.0, sr=sr, syllables=len(texts[1]), syllable_s=0.14, gap_s=0.04, amp=0.22, vibrato_st=1.0), sr),
        ]
        arc = audit_dramatic_arc_contrast(wavs_2of3, texts, expected_emotions=["calm", "panicked_burst"])
        self.assertFalse(arc["passed"], arc)
        self.assertIn("flat_script_reading_monotony", arc["defect_codes"])
        self.assertEqual(arc["flat_axes_count"], 2)
        self.assertFalse(arc["contrast_flat_flags"]["f0_flat"])

    def test_no_legacy_hardcodes_and_io_utils_delegates_ffmpeg(self) -> None:
        self.assertNotIn("rain_platform_umbrella", ACOUSTIC_PRESETS)
        self.assertEqual(DEFAULT_ACOUSTIC_PRESET, "neutral_room")
        io_src = (REPO_ROOT / "koma_h3/_compat/io_utils.py").read_text(encoding="utf-8")
        self.assertIn("koma_h3.core.paths", io_src)
        self.assertNotIn("ms-playwright", io_src)
        self.assertEqual(io_utils.find_ffmpeg(), core_paths.find_ffmpeg())
        self.assertEqual(native_executors.resolve_ffmpeg_executable(), core_paths.find_ffmpeg())

        forbidden = ("WATANARE_VOCAL_GT_REF", "rain_platform_umbrella", "高中男生")
        for path in _owned_python_files():
            text = path.read_text(encoding="utf-8")
            for tok in forbidden:
                self.assertNotIn(tok, text, f"Forbidden literal {tok!r} in {path}")
            self.assertLessEqual(len(text.splitlines()), 500, f"LOC cap exceeded: {path}")

        for facade in (
            REPO_ROOT / "koma_h3/runtime/native_executors.py",
            REPO_ROOT / "koma_h3/audio_acting/voice_designer.py",
            REPO_ROOT / "koma_h3/audio_acting/scene_acoustic_mixer.py",
        ):
            self.assertLessEqual(len(facade.read_text(encoding="utf-8").splitlines()), 250, str(facade))

    def test_facades_reexport_all_public_symbols_and_lazy_import_hygiene(self) -> None:
        for name in executors.__all__:
            self.assertTrue(hasattr(native_executors, name), f"native_executors missing {name}")
        for name in voice_bible.__all__:
            if name not in ("CLONE_STRIP_RE", "sanitize_speaker_id"):
                self.assertTrue(hasattr(voice_designer, name), f"voice_designer missing {name}")
        for name in stem_beds.__all__:
            self.assertTrue(hasattr(scene_acoustic_mixer, name), f"scene_acoustic_mixer missing {name}")
        for name in (
            "ACOUSTIC_PRESETS",
            "DEFAULT_ACOUSTIC_PRESET",
            "apply_acoustic_preset_to_array",
            "extract_clean_ambience_bed",
            "mix_scene_audio_array",
        ):
            self.assertTrue(hasattr(adr_dsp, name))
            self.assertTrue(hasattr(scene_acoustic_mixer, name))
        for name in (
            "mix_anime_adr_stems",
            "mix_scene_audio_wav",
            "remux_video_with_adr_stems",
            "remux_video_with_scene_audio",
        ):
            self.assertTrue(hasattr(adr_remux, name))
            self.assertTrue(hasattr(scene_acoustic_mixer, name))

        self.assertEqual(CANONICAL_TRUE_PEAK_CEILING_DBTP, -1.0)
        self.assertEqual(CANONICAL_MAX_CLIP_RATIO, 0.0)

        probe = (
            "import json, sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3._workers.tts_worker, koma_h3._workers.voxcpm2_worker, koma_h3._workers.upscale_worker, "
            "koma_h3.runtime.native_executors, koma_h3.audio_acting, koma_h3.audio_acting.voice_designer, "
            "koma_h3.audio_acting.scene_acoustic_mixer, koma_h3._compat.io_utils; "
            "banned = ('torch', 'scipy', 'cv2', 'PIL', 'onnxruntime', 'diffusers', 'transformers', 'qwen_tts', 'voxcpm', 'soundfile'); "
            "print(json.dumps([m for m in banned if m in sys.modules]))"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertEqual(json.loads(proc.stdout.strip()), [])


if __name__ == "__main__":
    unittest.main()
