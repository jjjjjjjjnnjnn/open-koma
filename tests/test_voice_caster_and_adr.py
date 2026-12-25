"""Offline CPU tests for voice-first auto-casting & split-stem Japanese anime ADR mixer."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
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

from koma_h3._compat.io_utils import find_ffmpeg
from koma_h3.audio_acting.acting_router import VoiceCastSpec
from koma_h3.audio_acting.adr_dsp import extract_clean_ambience_bed
from koma_h3.audio_acting.adr_remux import mix_anime_adr_stems, remux_video_with_adr_stems
from koma_h3.audio_acting import voice_caster
from koma_h3.audio_acting.voice_caster import (
    SPEAKER_COSINE_ADVISORY_ONLY,
    build_casting_variants,
    build_human_scratch_vc_plan,
    pad_vocal_to_shot_timeline,
    score_voice_take_against_anime_gt,
)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 24000) -> Path:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        ch = 1
        pcm = np.round(np.clip(arr, -0.999, 0.999) * 32766.0).astype("<i2")
    else:
        ch = arr.shape[1]
        pcm = np.round(np.clip(arr, -0.999, 0.999) * 32766.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return path


def _read_wav(path: Path) -> tuple[np.ndarray, int, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch)
    return arr, sr, ch


def _synth_voice_wave(
    f0_a: float,
    f0_b: float,
    *,
    sr: int = 24000,
    add_air: bool = True,
    air_scale: float = 1.0,
    lead_sil_s: float = 0.25,
) -> np.ndarray:
    rng = np.random.default_rng(7)
    lead = np.zeros(int(lead_sil_s * sr), dtype=np.float64)
    parts: list[np.ndarray] = [lead]
    for dur, a, b in ((0.75, f0_a, f0_b), (0.28, 0.0, 0.0), (0.85, f0_b, f0_a)):
        n = int(round(dur * sr))
        if a <= 0.0:
            parts.append(np.zeros(n, dtype=np.float64))
            continue
        t = np.arange(n, dtype=np.float64) / sr
        f_inst = np.linspace(a, b, n)
        ph = 2.0 * math.pi * np.cumsum(f_inst) / sr
        env = np.hanning(n) ** 0.35
        sig = 0.28 * env * (0.68 * np.sin(ph) + 0.18 * np.sin(2.0 * ph) + 0.08 * np.sin(3.0 * ph))
        if add_air:
            # Light crisp studio upper-air component (5.5 kHz & 7.5 kHz breath shimmer)
            sig += (0.045 * air_scale) * env * np.sin(2.0 * math.pi * 5800.0 * t)
            sig += (0.025 * air_scale) * env * rng.standard_normal(n)
        parts.append(sig)
    parts.append(np.zeros(int(0.25 * sr), dtype=np.float64))
    return np.concatenate(parts)


class TestVoiceCasterAndADR(unittest.TestCase):
    def test_variants_and_scratch_plan(self) -> None:
        cast = VoiceCastSpec(name="akira_demo", age_years=17, expected_f0_band_hz=(110.0, 185.0))
        vars_ = build_casting_variants("今天东南风，顺手挡一下。", cast, k=5, base_seed=20261221)
        self.assertEqual(len(vars_), 5)
        self.assertEqual(len({v.seed for v in vars_}), 5)
        for v in vars_:
            self.assertNotIn("高中男生", v.instruct_zh)
            self.assertIsNone(re.search(r"\d+\s*Hz", v.instruct_zh, re.IGNORECASE))
            self.assertNotIn("高频", v.instruct_zh)
            self.assertNotIn("绝不", v.instruct_zh)
            self.assertNotIn("绝无", v.instruct_zh)
            self.assertNotIn("，……", v.text_sculpted)
            self.assertGreaterEqual(v.temperature, 0.72)
            self.assertLessEqual(v.temperature, 0.92)
        plan = build_human_scratch_vc_plan("你好", "akira_demo")
        self.assertFalse(plan["ready"])
        self.assertIn("zero GPL", plan["license_note"])
        self.assertFalse(hasattr(voice_caster, "WATANARE_VOCAL_GT_REF"))
        self.assertTrue(SPEAKER_COSINE_ADVISORY_ONLY)

    def test_gt_scoring_rejects_baritone_and_ranks_f0_distance(self) -> None:
        cast = VoiceCastSpec(name="akira_demo", age_years=17, expected_f0_band_hz=(110.0, 185.0))
        with tempfile.TemporaryDirectory() as tmp:
            cand_a_reg = _write_wav(Path(tmp) / "cand_a_reg.wav", _synth_voice_wave(114.0, 122.0, add_air=True), 24000)
            baritone_w = _write_wav(Path(tmp) / "baritone.wav", _synth_voice_wave(82.0, 94.0, add_air=False), 24000)
            miss_210_w = _write_wav(Path(tmp) / "miss_210.wav", _synth_voice_wave(186.0, 234.0, add_air=True, air_scale=0.6), 24000)
            flip_375_w = _write_wav(Path(tmp) / "flip_375.wav", _synth_voice_wave(340.0, 410.0, add_air=True, air_scale=1.2), 24000)

            s_cand_a = score_voice_take_against_anime_gt(cand_a_reg, cast, target_speech_window_s=2.4)
            s_bad = score_voice_take_against_anime_gt(baritone_w, cast, target_speech_window_s=2.4)
            s_210 = score_voice_take_against_anime_gt(miss_210_w, cast, target_speech_window_s=2.4)
            s_375 = score_voice_take_against_anime_gt(flip_375_w, cast, target_speech_window_s=2.4)

            self.assertTrue(s_cand_a.passed_hard_gates or s_cand_a.f0_median_hz >= 110.0)
            self.assertGreaterEqual(s_cand_a.f0_median_hz, 110.0)
            self.assertLessEqual(s_cand_a.f0_median_hz, 185.0)
            self.assertFalse(s_bad.passed_hard_gates)
            self.assertLess(s_bad.f0_median_hz, 110.0)
            self.assertGreater(s_cand_a.total_score, s_bad.total_score + 30.0)
            # 210 Hz mild miss (no air!) MUST strictly outrank 375 Hz gender flip (high air!).
            self.assertGreater(s_375.air_4k_10k_ratio, s_210.air_4k_10k_ratio)
            self.assertGreater(s_210.total_score, s_375.total_score)

    def test_pad_vocal_to_shot_timeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_w = _write_wav(Path(tmp) / "src.wav", _synth_voice_wave(150.0, 180.0, lead_sil_s=0.60), 24000)
            out_w = Path(tmp) / "padded.wav"
            info = pad_vocal_to_shot_timeline(src_w, out_w, shot_duration_s=5.167, speech_start_s=1.35, target_sr=32000)
            self.assertEqual(info["status"], "ok")
            arr, sr, ch = _read_wav(out_w)
            self.assertEqual(sr, 32000)
            self.assertEqual(ch, 2)
            self.assertAlmostEqual(arr.shape[0] / sr, 5.167, places=2)
            # First 1.2s must remain strictly silent (excess 0.60s lead silence trimmed!).
            pre_rms = float(np.sqrt(np.mean(arr[: int(1.20 * sr)] ** 2)))
            self.assertLess(pre_rms, 1e-4)
            mid_rms = float(np.sqrt(np.mean(arr[int(1.45 * sr) : int(2.05 * sr)] ** 2)))
            self.assertGreater(mid_rms, 0.05)

    def test_extract_ambience_sidechain_ducking_and_adr_remux(self) -> None:
        sr = 32000
        dur_s = 5.167
        n = int(round(dur_s * sr))
        rng = np.random.default_rng(123)
        # Quiet rain ambience bed throughout + loud corrupted vocal blast inside [1.35, 3.85]s
        rain = 0.04 * rng.standard_normal((n, 2))
        corrupt = rain.copy()
        s_i, e_i = int(1.35 * sr), int(3.85 * sr)
        t_v = np.arange(e_i - s_i, dtype=np.float64) / sr
        blast = 0.55 * np.sin(2.0 * math.pi * 400.0 * t_v)
        corrupt[s_i:e_i, 0] += blast
        corrupt[s_i:e_i, 1] += blast

        with tempfile.TemporaryDirectory() as tmp:
            raw_w = _write_wav(Path(tmp) / "raw_h3.wav", corrupt, sr)
            bed_w = Path(tmp) / "clean_bed.wav"
            amb_info = extract_clean_ambience_bed(raw_w, bed_w, speech_window_s=(1.35, 3.85), target_sr=sr)
            self.assertEqual(amb_info["status"], "ok")
            bed_arr, b_sr, b_ch = _read_wav(bed_w)
            self.assertEqual((b_sr, b_ch), (sr, 2))
            # Corrupted 400 Hz speech blast must be gone from the extracted clean bed!
            mid_bed_rms = float(np.sqrt(np.mean(bed_arr[s_i:e_i] ** 2)))
            self.assertLess(mid_bed_rms, 0.08)

            # Sidechain ducking check: continuous ambience bed + clean vocal only in [1.5, 3.0]s
            clean_voc = np.zeros((n, 2), dtype=np.float64)
            tv2 = np.arange(int(1.5 * sr), dtype=np.float64) / sr
            v_tone = 0.45 * np.sin(2.0 * math.pi * 170.0 * tv2)
            clean_voc[int(1.5 * sr) : int(3.0 * sr), 0] = v_tone
            clean_voc[int(1.5 * sr) : int(3.0 * sr), 1] = v_tone
            voc_w = _write_wav(Path(tmp) / "voc.wav", clean_voc, sr)
            const_bed_w = _write_wav(Path(tmp) / "const_bed.wav", 0.08 * np.ones((n, 2)) * np.sin(2.0 * math.pi * 80.0 * np.arange(n)[:, None] / sr), sr)

            out_adr_w = Path(tmp) / "adr_master.wav"
            mix_rep = mix_anime_adr_stems(voc_w, const_bed_w, out_adr_w, preset="neutral_room", pan=-0.16, sidechain_duck_db=-4.5, limit_dbfs=-1.0)
            self.assertTrue(mix_rep["passes_true_peak"])
            self.assertLessEqual(mix_rep["output_stats"]["peak_dbfs"], -0.5)
            self.assertEqual(mix_rep["output_stats"]["clip_ratio"], 0.0)
            self.assertLessEqual(mix_rep["max_applied_duck_db"], -4.0)

            # End-to-end remux_video_with_adr_stems with real FFmpeg
            ffmpeg = find_ffmpeg()
            if ffmpeg is not None:
                src_mp4 = Path(tmp) / "src.mp4"
                dst_mp4 = Path(tmp) / "dst_adr.mp4"
                gen = subprocess.run(
                    [
                        str(ffmpeg), "-y",
                        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=5.17:r=24",
                        "-i", str(raw_w),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                        str(src_mp4),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                self.assertEqual(gen.returncode, 0)
                mux_rep = remux_video_with_adr_stems(src_mp4, voc_w, dst_mp4, speech_window_s=(1.35, 3.85))
                self.assertEqual(mux_rep["status"], "ok")
                self.assertTrue(dst_mp4.is_file())
                self.assertTrue(mux_rep["adr_mix_report"]["passes_true_peak"])

    def test_extract_ambience_removes_spilled_voice_tail(self) -> None:
        sr = 32000
        dur_s = 5.167
        n = int(round(dur_s * sr))
        rng = np.random.default_rng(99)
        rain = 0.025 * rng.standard_normal((n, 2))
        corrupt = rain.copy()
        # Main voice in [1.35, 3.85] PLUS spilled trailing syllable in [3.85, 4.55]!
        s_i, e_tail = int(1.35 * sr), int(4.55 * sr)
        t_v = np.arange(e_tail - s_i, dtype=np.float64) / sr
        voice_plus_tail = 0.35 * np.sin(2.0 * math.pi * 165.0 * t_v)
        corrupt[s_i:e_tail, 0] += voice_plus_tail
        corrupt[s_i:e_tail, 1] += voice_plus_tail

        with tempfile.TemporaryDirectory() as tmp:
            raw_w = _write_wav(Path(tmp) / "raw_tail.wav", corrupt, sr)
            bed_w = Path(tmp) / "clean_tail_bed.wav"
            info = extract_clean_ambience_bed(raw_w, bed_w, speech_window_s=(1.35, 3.85), target_sr=sr)
            self.assertEqual(info["status"], "ok")
            bed_arr, _, _ = _read_wav(bed_w)
            tail_s, tail_e = int(3.88 * sr), int(4.52 * sr)
            in_tail_rms = float(np.sqrt(np.mean(corrupt[tail_s:tail_e] ** 2)))
            out_tail_rms = float(np.sqrt(np.mean(bed_arr[tail_s:tail_e] ** 2)))
            drop_db = 20.0 * math.log10(max(in_tail_rms, 1e-6) / max(out_tail_rms, 1e-6))
            self.assertGreaterEqual(drop_db, 12.0, f"Expected >= 12 dB tail suppression, got {drop_db:.2f} dB")

    def test_zero_top_level_torch_in_fresh_subprocess(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(STUDIO_ROOT)!r}); "
            "import koma_h3.audio_acting; "
            "import koma_h3.audio_acting.voice_caster; "
            "import koma_h3.audio_acting.stem_beds; "
            "assert 'torch' not in sys.modules, 'torch leaked'; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
