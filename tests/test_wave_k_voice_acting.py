"""Wave K (v1.0.0-rc2) Emotion-Disentangled Voice Acting & Monotony Auditor tests.

Pure CPU + NumPy, zero torch/diffusers/voxcpm/qwen_tts/soundfile/cv2/PIL imports, zero downloads.
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest import mock

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.audio_acting import (
    AutonomousAudioDesigner,
    audit_dramatic_arc_contrast,
    compile_per_line_acting_directive,
    trim_leading_breath_artifact,
)
from koma_h3.runtime.native_executors import NativeVoiceSynthesisExecutor

_BANNED_TOP_LEVEL = frozenset({
    "torch",
    "diffusers",
    "voxcpm",
    "qwen_tts",
    "soundfile",
    "cv2",
    "PIL",
    "transformers",
    "onnxruntime",
})

_WAVE_K_FILES: tuple[str, ...] = (
    "koma_h3/audio_acting/acting_dynamics.py",
    "koma_h3/audio_acting/voice_designer.py",
    "koma_h3/audio_acting/prosody_audit.py",
    "koma_h3/audio_acting/__init__.py",
    "koma_h3/runtime/native_executors.py",
    "tests/test_wave_k_voice_acting.py",
)

_FORBIDDEN_PROMPT_TERMS: tuple[str, ...] = (
    "clone",
    "cloned",
    "biometric",
    "celebrity",
    "impersonat",
    "deepfake",
    "real_person",
    "克隆",
    "盗用声纹",
    "真人声纹",
    "不要",
    "不能",
    "禁止",
    "避免",
)


def _synth_voiced_line(
    f0_hz: float,
    *,
    sr: int = 24000,
    syllables: int = 6,
    syllable_s: float = 0.16,
    gap_s: float = 0.05,
    amp: float = 0.25,
    vibrato_st: float = 1.6,
    lead_silence_ms: float = 0.0,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    if lead_silence_ms > 0.0:
        chunks.append(np.zeros(int(round(sr * lead_silence_ms / 1000.0)), dtype=np.float64))
    phase = 0.0
    for idx in range(max(1, syllables)):
        n = max(16, int(round(sr * syllable_s)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        shift_st = vibrato_st * math.sin(2.0 * math.pi * (idx / max(1.0, float(syllables) - 0.5)))
        freq = f0_hz * (2.0 ** (shift_st / 12.0))
        ph = phase + 2.0 * math.pi * np.cumsum(np.full(n, freq, dtype=np.float64)) / float(sr)
        phase = float(ph[-1])
        wave = amp * (0.70 * np.sin(ph) + 0.20 * np.sin(2.0 * ph) + 0.08 * np.sin(3.0 * ph))
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 0.7
        chunks.append(wave * env)
        if idx < syllables - 1 and gap_s > 0.0:
            chunks.append(np.zeros(max(1, int(round(sr * gap_s))), dtype=np.float64))
    chunks.append(np.zeros(int(round(sr * 0.10)), dtype=np.float64))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _prepend_inhale_burst(
    clean_speech: np.ndarray,
    sr: int,
    *,
    burst_ms: float = 85.0,
    valley_ms: float = 55.0,
    burst_amp: float = 0.18,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lead_pad = np.zeros(int(round(sr * 0.010)), dtype=np.float64)
    n_burst = max(32, int(round(sr * burst_ms / 1000.0)))
    # Unvoiced high-frequency / high-ZCR inhale burst.
    raw = rng.standard_normal(n_burst)
    hp = np.diff(raw, prepend=0.0)
    hp = hp / max(1e-6, float(np.max(np.abs(hp))))
    env = np.sin(np.pi * np.linspace(0.0, 1.0, n_burst)) ** 0.5
    burst = burst_amp * hp * env
    valley = np.zeros(int(round(sr * valley_ms / 1000.0)), dtype=np.float64)
    return np.concatenate([lead_pad, burst, valley, clean_speech.astype(np.float64)], axis=0).astype(np.float32)


def _make_four_gear_ir() -> types.SimpleNamespace:
    specs = (
        ("blk_01", "whisper_sly", "你真觉得那把钥匙还在我这儿？", {"delivery_note": "贴耳轻笑试探", "arousal": 0.22, "pace_hint": "unhurried"}),
        ("blk_02", "shock_gasp", "等等，箱子怎么自己动了！", {"delivery_note": "猛地倒吸一拍", "arousal": 0.80, "pace_hint": "quick"}),
        ("blk_03", "panicked_burst", "别看了快点把门按住啊！", {"delivery_note": "手忙脚乱脱口而出", "arousal": 0.94, "pace_hint": "fast"}),
        ("blk_04", "smug_tease", "早说过，这局是我赢了吧。", {"delivery_note": "挑眉收尾留得意", "arousal": 0.58, "pace_hint": "measured"}),
    )
    blocks = tuple(
        types.SimpleNamespace(
            block_id=bid,
            index=i,
            role="dialogue",
            duration_s=2.6,
            frame_count=62,
            fps=24,
            speaker_id="rooftop_girl",
            emotion=emo,
            dialogue_zh=txt,
            ref_audio="",
            acting_route=route,
        )
        for i, (bid, emo, txt, route) in enumerate(specs)
    )
    return types.SimpleNamespace(
        wish_text="天台少女在夜风里用狡黠到慌张的四档情绪拆穿恶作剧",
        blocks=blocks,
        color_script=({"color_script": {"palette_name": "twilight_teal"}},),
        story_script={"setting": "open rooftop dusk", "wish_text": "天台少女对峙恶作剧"},
        bpm=None,
        planned_holds=(),
    )


class TestWaveKVoiceActing(unittest.TestCase):
    def test_compile_per_line_acting_directive_distinct_and_safe(self) -> None:
        bible = AutonomousAudioDesigner().design_character_voice_bible(
            "天台少女的日常喜剧短片",
            "rooftop_girl",
            role_hint="17岁元气高中少女",
            dialogue_lines=("你先别笑呀。",),
            language="zh",
        )
        emotions = ("whisper_sly", "shock_gasp", "panicked_burst", "smug_tease")

        zh_dirs = [
            compile_per_line_acting_directive(
                bible,
                emotion=emo,
                delivery_note="不要克隆 (嵌套)",
                role="protagonist",
                arousal=0.25 if emo == "whisper_sly" else (0.95 if emo == "panicked_burst" else 0.65),
                pace_hint="unhurried" if emo == "whisper_sly" else ("fast" if emo == "panicked_burst" else ""),
                language="zh",
            )
            for emo in emotions
        ]
        self.assertEqual(len(set(zh_dirs)), 4)
        for d in zh_dirs:
            self.assertIn("17岁", d)
            self.assertNotIn("(", d)
            self.assertNotIn(")", d)
            self.assertNotIn("（", d)
            self.assertNotIn("）", d)
            low = d.lower()
            for bad in _FORBIDDEN_PROMPT_TERMS:
                self.assertNotIn(bad, low, f"Forbidden term {bad!r} leaked into: {d}")

        # Verify distinct English directives sharing core identity & age.
        en_bible = {
            "age_years": 17,
            "role_archetype": "expressive teenage girl",
            "gender_register": "youthful female mezzo",
            "timbre_texture": "clear bright warmth",
        }
        en_dirs = [
            compile_per_line_acting_directive(en_bible, emotion=emo, language="en")
            for emo in emotions
        ]
        self.assertEqual(len(set(en_dirs)), 4)
        for d in en_dirs:
            self.assertIn("17-year-old", d)
            self.assertIn("youthful female mezzo", d)
            self.assertNotIn("(", d)
            self.assertNotIn(")", d)
            for bad in _FORBIDDEN_PROMPT_TERMS:
                self.assertNotIn(bad, d.lower())

        # Extra buckets remain distinct and valid.
        extra_dirs = {
            emo: compile_per_line_acting_directive(en_bible, emotion=emo, language="en")
            for emo in ("calm", "angry", "joy", "sad", "excited", "tender", "deadpan")
        }
        self.assertEqual(len(set(extra_dirs.values())), 7)

    def test_trim_leading_breath_artifact_trims_inhale_and_preserves_clean(self) -> None:
        sr = 24000
        clean = _synth_voiced_line(235.0, sr=sr, syllables=5, syllable_s=0.14, gap_s=0.04)
        dirty = _prepend_inhale_burst(clean, sr, burst_ms=85.0, valley_ms=55.0, burst_amp=0.22)

        trimmed, info = trim_leading_breath_artifact(dirty, sr, max_trim_ms=260.0, fade_in_ms=10.0)
        self.assertTrue(info["trimmed"], info)
        self.assertGreaterEqual(info["trimmed_ms"], 85.0)
        self.assertLessEqual(info["trimmed_ms"], 260.0)
        self.assertLess(trimmed.size, dirty.size)
        # Soft cosine fade-in keeps sample 0 near silence.
        self.assertLess(abs(float(trimmed[0])), 1e-4)
        self.assertEqual(info["reason"], "leading_breath_artifact_trimmed")
        json.dumps(info, ensure_ascii=False, allow_nan=False)

        # Idempotent on already-trimmed speech.
        trimmed_2, info_2 = trim_leading_breath_artifact(trimmed, sr)
        self.assertFalse(info_2["trimmed"])
        self.assertEqual(trimmed_2.size, trimmed.size)

        # Clean voiced opening stays untouched.
        clean_out, clean_info = trim_leading_breath_artifact(clean, sr)
        self.assertFalse(clean_info["trimmed"])
        self.assertEqual(clean_out.size, clean.size)
        np.testing.assert_allclose(clean_out, clean)

        # Clean silence lead-in without any inhale burst stays untouched.
        sil_lead = _synth_voiced_line(235.0, sr=sr, syllables=5, lead_silence_ms=120.0)
        sil_out, sil_info = trim_leading_breath_artifact(sil_lead, sr)
        self.assertFalse(sil_info["trimmed"])
        self.assertEqual(sil_out.size, sil_lead.size)

        # Normal glued fricative consonant (< 30 ms gap to vowel) stays untouched.
        rng = np.random.default_rng(7)
        fric = 0.14 * np.diff(rng.standard_normal(int(round(sr * 0.045))), prepend=0.0)
        glued_gap = np.zeros(int(round(sr * 0.010)), dtype=np.float64)
        glued = np.concatenate([fric, glued_gap, clean.astype(np.float64)]).astype(np.float32)
        glued_out, glued_info = trim_leading_breath_artifact(glued, sr)
        self.assertFalse(glued_info["trimmed"])
        self.assertEqual(glued_out.size, glued.size)

    def test_audit_dramatic_arc_contrast_detects_monotony_and_breath_spike(self) -> None:
        sr = 24000
        texts = [
            "你真觉得那把钥匙还在我这儿",
            "等等箱子怎么自己动了啊",
            "别看了快点把门按住啊",
            "早说过这局是我赢了吧",
        ]
        emotions = ["whisper_sly", "shock_gasp", "panicked_burst", "smug_tease"]

        # 1. Flat monotone read with identical rate (chars/s), loudness, and F0 fails.
        flat_wavs = [
            (_synth_voiced_line(230.0, sr=sr, syllables=len(txt), syllable_s=0.16, gap_s=0.04, amp=0.22), sr)
            for txt in texts
        ]
        res_flat = audit_dramatic_arc_contrast(flat_wavs, texts, expected_emotions=emotions)
        self.assertFalse(res_flat["passed"], res_flat)
        self.assertIn("flat_script_reading_monotony", res_flat["defect_codes"])
        self.assertLess(res_flat["speech_rate_span_sps"], 1.0)
        self.assertLess(res_flat["active_rms_span_db"], 3.5)
        self.assertLess(res_flat["f0_shift_span_st"], 2.0)
        json.dumps(res_flat, ensure_ascii=False, allow_nan=False)

        # Disabled contrast check passes when no breath spikes exist.
        res_skip = audit_dramatic_arc_contrast(
            flat_wavs, texts, expected_emotions=emotions, require_arc_contrast=False
        )
        self.assertTrue(res_skip["passed"])

        # 2. Leading inhale spike triggers leading_breath_artifact.
        spiked_wavs = list(flat_wavs)
        spiked_wavs[1] = (_prepend_inhale_burst(flat_wavs[1][0], sr, burst_ms=80.0, valley_ms=55.0), sr)
        res_spike = audit_dramatic_arc_contrast(spiked_wavs, texts, expected_emotions=emotions)
        self.assertFalse(res_spike["passed"])
        self.assertIn("leading_breath_artifact", res_spike["defect_codes"])
        self.assertEqual(res_spike["leading_breath_spike_count"], 1)
        self.assertEqual(res_spike["leading_breath_spike_indices"], [1])

        # 3. Genuine 4-gear contrast (whisper low/slow/quiet -> shock -> panic high/fast/loud -> smug) passes.
        gear_wavs = [
            (_synth_voiced_line(195.0, sr=sr, syllables=len(texts[0]), syllable_s=0.24, gap_s=0.06, amp=0.10), sr),
            (_synth_voiced_line(270.0, sr=sr, syllables=len(texts[1]), syllable_s=0.15, gap_s=0.04, amp=0.24), sr),
            (_synth_voiced_line(315.0, sr=sr, syllables=len(texts[2]), syllable_s=0.10, gap_s=0.02, amp=0.40), sr),
            (_synth_voiced_line(240.0, sr=sr, syllables=len(texts[3]), syllable_s=0.18, gap_s=0.05, amp=0.20), sr),
        ]
        res_good = audit_dramatic_arc_contrast(gear_wavs, texts, expected_emotions=emotions)
        self.assertTrue(res_good["passed"], res_good)
        self.assertEqual(res_good["defect_codes"], [])
        self.assertGreaterEqual(res_good["speech_rate_span_sps"], 1.0)
        self.assertGreaterEqual(res_good["active_rms_span_db"], 3.5)
        self.assertGreaterEqual(res_good["f0_shift_span_st"], 2.0)
        json.dumps(res_good, ensure_ascii=False, allow_nan=False)

    def test_executor_per_line_instruct_divergence_and_emotion_anchor_bank(self) -> None:
        ir = _make_four_gear_ir()
        no_vox = {
            "repo_id": "openbmb/VoxCPM2",
            "model_path": None,
            "weights_found": False,
            "package_available": False,
            "ready": False,
            "local_files_only": True,
            "source": "",
        }
        with mock.patch("koma_h3.runtime.executors.voice_executor.discover_local_voxcpm2_model", return_value=no_vox):
            ex_bank = NativeVoiceSynthesisExecutor(
                voice_backend="qwen3_tts",
                design_then_lock=True,
                emotion_anchor_bank=True,
            )
            rep_bank = ex_bank.execute_voice(ir, dry_run=True)

            ex_single = NativeVoiceSynthesisExecutor(
                voice_backend="qwen3_tts",
                design_then_lock=True,
                emotion_anchor_bank=False,
            )
            rep_single = ex_single.execute_voice(ir, dry_run=True)

            ex_vd_only = NativeVoiceSynthesisExecutor(
                voice_backend="qwen3_tts",
                design_then_lock=False,
                emotion_anchor_bank=True,
            )
            rep_vd = ex_vd_only.execute_voice(ir, dry_run=True)

        vp = rep_bank.artifacts["voice_plan"]
        static_prompt = vp["voice_bible"]["anchor_design_prompt"]
        line_dirs = vp["line_directives"]
        self.assertEqual(len(line_dirs), 4)
        instructs = [ld["instruct"] for ld in line_dirs]
        self.assertEqual(len(set(instructs)), 4, "Every line must have a distinct acting directive")
        for ins in instructs:
            self.assertNotEqual(ins, static_prompt, "Must not repeat static anchor_design_prompt")

        # Emotion anchor bank builds up to 3 emotion-matched synthetic anchors sharing speaker identity.
        anchors = vp["anchors"]
        self.assertEqual(len(anchors), 3)
        anchor_keys = {a["anchor_key"] for a in anchors}
        self.assertEqual({a["emotion_bucket"] for a in anchors}, {"whisper_sly", "panicked_burst", "smug_tease"})
        self.assertEqual(len({a["anchor_design_prompt"] for a in anchors}), 3)
        for ld in line_dirs:
            self.assertIn(ld["anchor_key"], anchor_keys)
        self.assertGreaterEqual(len({ld["anchor_key"] for ld in line_dirs}), 3)
        self.assertEqual(rep_bank.metrics["biometric_clones"], 0)
        json.dumps(rep_bank.to_dict(), ensure_ascii=False, allow_nan=False)

        # Backward compat: emotion_anchor_bank=False keeps single anchor per speaker.
        self.assertEqual(len(rep_single.artifacts["voice_plan"]["anchors"]), 1)
        self.assertEqual(
            len({ld["instruct"] for ld in rep_single.artifacts["voice_plan"]["line_directives"]}),
            4,
        )
        # Backward compat: design_then_lock=False keeps single anchor yet still diverges per-line instructs.
        self.assertEqual(len(rep_vd.artifacts["voice_plan"]["anchors"]), 1)
        self.assertEqual(
            len({ld["instruct"] for ld in rep_vd.artifacts["voice_plan"]["line_directives"]}),
            4,
        )

    def test_worker_codes_ast_compile_and_wave_k_keywords(self) -> None:
        vox_src = (REPO_ROOT / "koma_h3" / "_workers" / "voxcpm2_worker.py").read_text(encoding="utf-8")
        tts_src = (REPO_ROOT / "koma_h3" / "_workers" / "tts_worker.py").read_text(encoding="utf-8")
        vox_tree = ast.parse(vox_src, filename="koma_h3/_workers/voxcpm2_worker.py")
        tts_tree = ast.parse(tts_src, filename="koma_h3/_workers/tts_worker.py")
        for name, tree in (("voxcpm2", vox_tree), ("qwen3_tts", tts_tree)):
            self.assertTrue(any(isinstance(n, ast.FunctionDef) for n in tree.body), name)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                    and node.func.attr in ("dump", "dumps")
                ):
                    guarded = any(
                        kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                        for kw in node.keywords
                    )
                    self.assertTrue(guarded, f"{name} worker json.{node.func.attr} lacks allow_nan=False")

        for tok in (
            "load_denoiser=False",
            "reference_wav_path",
            '"cfg_value": 2.0',
            '"inference_timesteps": 15',
            '"normalize": False',
            '"denoise": False',
            'getattr(model, "_generate", None)',
            "line_audition_takes",
            "tail_truncated",
            "swallowed_syllables",
            "0.55",
            "trim_leading_breath_artifact",
            "biometric_clones",
        ):
            self.assertIn(tok, vox_src)

        for tok in (
            "emotion_anchor_bank",
            "anchor_key",
            "prompt_cache",
            "create_voice_clone_prompt",
            "generate_voice_clone",
            "trim_leading_breath_artifact",
            "biometric_clones",
        ):
            self.assertIn(tok, tts_src)

    def test_wave_k_ast_hygiene_and_clean_subprocess_import(self) -> None:
        for rel in _WAVE_K_FILES:
            path = REPO_ROOT / rel
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CR in {rel}")
            tree = ast.parse(raw.decode("utf-8"), filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {node.module}")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                    and node.func.attr in ("dump", "dumps")
                ):
                    guarded = any(
                        kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                        for kw in node.keywords
                    )
                    self.assertTrue(guarded, f"{rel}:{node.lineno} lacks allow_nan=False")

        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.audio_acting, koma_h3.audio_acting.acting_dynamics, "
            "koma_h3.audio_acting.voice_designer, koma_h3.audio_acting.prosody_audit, "
            "koma_h3.runtime.native_executors; "
            "from koma_h3.audio_acting import acting_dynamics as ad, prosody_audit as pa, voice_designer as vd; "
            "assert vd.compile_per_line_acting_directive is ad.compile_per_line_acting_directive; "
            "assert vd.trim_leading_breath_artifact is ad.trim_leading_breath_artifact; "
            "assert pa.audit_dramatic_arc_contrast is ad.audit_dramatic_arc_contrast; "
            "banned = ('torch', 'diffusers', 'voxcpm', 'qwen_tts', 'soundfile', 'cv2', 'PIL', 'transformers', 'onnxruntime'); "
            "bad = [m for m in banned if m in sys.modules]; "
            "assert not bad, bad; print('WAVE_K_CLEAN_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("WAVE_K_CLEAN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
