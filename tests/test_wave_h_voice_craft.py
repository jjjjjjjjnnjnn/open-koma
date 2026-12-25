"""Wave H voice-craft tests: text-layer delivery, emotion arc smoothing, SSR pool,
10-condition prosody regression matrix, intelligibility audit, and R19-001 Stage 0 fixes.

Pure CPU, zero torch/diffusers/qwen_tts/soundfile, zero external HTTP/daemon calls.
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import sys
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3._compat.script_anti_ai import lint_text_segment
from koma_h3.audio_acting import (
    AutonomousAudioDesigner,
    audit_speech_intelligibility,
    build_prosody_regression_matrix,
    rank_ssr_audition_pool,
    rewrite_line_for_spoken_delivery,
    run_prosody_regression_matrix,
    sanitize_positive_voice_prompt,
    score_ssr_audition_take,
    smooth_emotion_arc,
)
from koma_h3.contracts_types import CharacterVoiceBible
from koma_h3.wish_brain._concept_engine import generate_divergent_concepts
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._intent_roles import infer_speaking_protagonist, resolve_speaker_role_alignment
from koma_h3.wish_brain._story_room_craft import request_live_scene_craft_payload
from koma_h3.wish_brain._story_room_runner import run_story_room
from koma_h3.memory.world_ledger import WorldStateLedger


def _synth_syllabic_voice(
    f0_hz: float,
    syllable_count: int = 8,
    *,
    sr: int = 24000,
    vibrato_st: float = 4.2,
    amp: float = 0.35,
    truncate_tail: bool = False,
    with_pauses: bool = True,
) -> np.ndarray:
    """Synthesize clean voiced waveform with distinct syllable envelopes and optional tail cut."""
    syl_s = 0.17
    gap_s = 0.05 if with_pauses else 0.01
    chunks: list[np.ndarray] = []
    phase = 0.0
    for idx in range(max(1, syllable_count)):
        n = int(round(sr * syl_s))
        t = np.arange(n, dtype=np.float64) / float(sr)
        # Vary pitch smoothly across syllables for natural prosody IQR.
        pitch_shift = vibrato_st * math.sin(2.0 * math.pi * (idx / max(1.0, syllable_count - 0.5)))
        freq = f0_hz * (2.0 ** ((pitch_shift + 0.6 * np.sin(2.0 * math.pi * 4.5 * t)) / 12.0))
        ph = phase + 2.0 * math.pi * np.cumsum(freq) / float(sr)
        phase = float(ph[-1]) if ph.size else phase
        raw = amp * (0.68 * np.sin(ph) + 0.22 * np.sin(2.0 * ph) + 0.08 * np.sin(3.0 * ph))
        # Smooth attack/release envelope per syllable so onsets are distinct.
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 0.75
        chunks.append(raw * env)
        if idx < syllable_count - 1:
            g_len = int(round(sr * (gap_s * (2.8 if (with_pauses and idx == syllable_count // 2) else 1.0))))
            chunks.append(np.zeros(g_len, dtype=np.float64))
    if not truncate_tail:
        chunks.append(np.zeros(int(round(sr * 0.16)), dtype=np.float64))
    sig = np.concatenate(chunks, axis=0)
    if truncate_tail:
        # Cut squarely at peak of the last syllable so tail RMS stays hot.
        keep = max(int(round(sr * 0.3)), sig.size - int(round(sr * 0.085)))
        sig = sig[:keep]
    return sig.astype(np.float32)


class _MockLiveCraftWriter:
    writer_kind = "local_gguf_mock"

    def __init__(self, json_payload: str, treatment_text: str = "") -> None:
        self.json_payload = json_payload
        self.treatment_text = treatment_text
        self.complete_calls: list[str] = []
        self.draft_calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.complete_calls.append(prompt)
        return self.json_payload

    def draft_creative_treatment(self, wish_text: str, *, archetype_hint: str = "", reflection_notes: str = "") -> str:
        self.draft_calls.append(wish_text)
        return self.treatment_text or (
            "【标题】旧表走动的那一刻\n"
            "【主题】守住日常节拍的人听见了细微偏差。\n"
            "【冲突】老钟表匠对着黑猫修理停摆怀表。\n"
            "【道具】怀表\n"
            "【伏笔】表壳边缘留着细微划痕。\n"
            "【反转】秒针先走了一格。\n"
            "【高潮】窗边影子晚了半拍。\n"
            "【台词】\n- 你看这根针。\n- 别急，听声音。\n"
            "【节拍】\n- 老钟表匠低眼校表。\n- 黑猫耳尖轻颤。\n- 怀表轻响一声。\n- 两人同时看向窗边。\n"
            "【结局】光线慢慢落到桌面。"
        )

    def rewrite_with_editorial_notes(self, draft_text: str, editorial_notes: str) -> str:
        return draft_text


class _MockFallbackWriter:
    writer_kind = "native_deterministic_fallback"

    def __init__(self) -> None:
        self.called = False

    def complete(self, prompt: str) -> str:
        self.called = True
        return "{}"


class TestWaveHVoiceCraft(unittest.TestCase):
    def test_text_layer_delivery_rewriter_zh_and_en(self) -> None:
        # 1. Warm declarative adds breath pause and soft particle without breaking meaning.
        zh_warm = rewrite_line_for_spoken_delivery("别急，你先坐下来歇一口气。", emotion="warm", cadence_hint="soft", language="zh")
        self.assertIn("……", zh_warm)
        self.assertTrue(zh_warm.endswith("呢。"))
        self.assertEqual(zh_warm, rewrite_line_for_spoken_delivery(zh_warm, emotion="warm", cadence_hint="soft", language="zh"))
        self.assertTrue(lint_text_segment(zh_warm, layer="dialogue")["valid"])

        # 2. Low-mood safety valve forbids brightening sad/vulnerable text.
        zh_sad = rewrite_line_for_spoken_delivery("我真的好累，感觉这次要搞砸了。", emotion="bright", language="zh")
        self.assertNotIn("！", zh_sad)
        self.assertNotIn("!", zh_sad)
        self.assertIn("……", zh_sad)

        en_sad = rewrite_line_for_spoken_delivery("I am exhausted and feel like I failed!", emotion="excited", language="en")
        self.assertNotIn("!", en_sad)
        self.assertTrue(en_sad.endswith("..."))

        # 3. Short-sentence burst throttle prevents over-pausing.
        short_burst = rewrite_line_for_spoken_delivery("好的。行。没问题。", emotion="neutral", language="zh")
        self.assertNotIn("……", short_burst)

        # 4. Long multi-clause line adds mid-utterance breath pause, strips trailing ellipsis.
        long_zh = rewrite_line_for_spoken_delivery(
            "把抽屉里的旧钥匙拿出来放在桌角。等门外那阵风停下来，我们再打开看看。",
            emotion="calm",
            language="zh",
        )
        self.assertIn("……", long_zh)
        self.assertFalse(long_zh.endswith("……"))

        # 5. Dangling colon cleanup and inline stage-tag stripping.
        dangling = rewrite_line_for_spoken_delivery("(sigh) 记住这个顺序：", emotion="calm", language="zh")
        self.assertNotIn("sigh", dangling.lower())
        self.assertTrue(dangling.endswith("。"))

        # 6. Shy hesitation is idempotent.
        hes_1 = rewrite_line_for_spoken_delivery("我其实刚才就想提醒你了。", emotion="shy", cadence_hint="unhurried", language="zh")
        hes_2 = rewrite_line_for_spoken_delivery(hes_1, emotion="shy", cadence_hint="unhurried", language="zh")
        self.assertTrue(hes_1.startswith("我、我"))
        self.assertEqual(hes_1, hes_2)

        # 7. English hesitation & bright delivery.
        en_hes = rewrite_line_for_spoken_delivery("I almost missed the bus.", emotion="hesitate", language="en")
        self.assertTrue(en_hes.lower().startswith("mm,"))
        self.assertEqual(en_hes, rewrite_line_for_spoken_delivery(en_hes, emotion="hesitate", language="en"))

        en_bright = rewrite_line_for_spoken_delivery("That finally worked, take a look.", emotion="playful", language="en")
        self.assertTrue(en_bright.endswith("!"))

        # 8. sanitize_positive_voice_prompt remains clean.
        clean_p = sanitize_positive_voice_prompt("140 Hz 温暖年轻声线，不要播音腔，never shout。", "温和合成声线。")
        self.assertNotIn("140", clean_p)
        self.assertNotIn("不要", clean_p)
        self.assertNotIn("never", clean_p.lower())

    def test_smooth_emotion_arc_and_twist_jump_preservation(self) -> None:
        raw_beats = [
            {"block_id": "b01", "role": "setup", "emotion": "calm"},
            {"block_id": "b02", "role": "dialogue", "emotion": "panic"},
            {"block_id": "b03", "role": "dialogue", "emotion": "panic"},
            {"block_id": "b04", "role": "twist", "emotion": "surprise", "pattern_interrupt": True},
            {"block_id": "b05", "role": "dialogue", "emotion": "whisper"},
        ]
        arc = smooth_emotion_arc(raw_beats, max_step_delta=0.25)
        self.assertEqual(len(arc), 5)
        self.assertEqual(arc[0]["transition_mode"], "opening_anchor")
        # Step 0->1 is smoothed and bounded <= 0.25.
        self.assertTrue(arc[1]["clamped"])
        self.assertLessEqual(abs(arc[1]["smoothed_arousal"] - arc[0]["smoothed_arousal"]), 0.2501)
        self.assertLessEqual(abs(arc[1]["smoothed_intensity"] - arc[0]["smoothed_intensity"]), 0.2501)
        # Step 1->2 continues smoothing cleanly.
        self.assertGreaterEqual(arc[2]["streak_count"], 1)
        # Step 3 is explicit pattern_interrupt / twist: sharp jump preserved.
        self.assertTrue(arc[3]["hard_jump_preserved"])
        self.assertEqual(arc[3]["transition_mode"], "hard_jump_preserved")
        self.assertAlmostEqual(arc[3]["smoothed_arousal"], arc[3]["raw_arousal"], places=3)
        # Step 4 returns to smooth clamping from twist peak.
        self.assertLessEqual(abs(arc[4]["smoothed_arousal"] - arc[3]["smoothed_arousal"]), 0.2501)
        json.dumps(arc, ensure_ascii=False, allow_nan=False)

        with self.assertRaises(ValueError):
            smooth_emotion_arc(raw_beats, max_step_delta=0.0)

    def test_multi_register_anchor_bank_and_ssr_scorer(self) -> None:
        designer = AutonomousAudioDesigner()
        bank = designer.design_multi_register_anchor_bank(
            "老钟表匠对黑猫低语，窗边怀表慢慢走动",
            "黑猫",
            scene_context="午后安静木桌钟表铺",
            dialogue_lines=("你听见秒针了吗？",),
            language="zh",
        )
        # Also verifies R19-001 speaker alignment propagated into the voice bible.
        self.assertIn("钟表匠", bank["speaker_id"])
        self.assertTrue(bank["synthetic_only"])
        self.assertEqual(bank["biometric_clones"], 0)
        self.assertEqual(bank["register_order"], ["neutral_core", "soft_intimate", "bright_expressive"])
        for reg_id in bank["register_order"]:
            reg = bank["registers"][reg_id]
            self.assertTrue(reg["synthetic_only"])
            self.assertEqual(reg["biometric_clones"], 0)
            # Every register validates cleanly as a strict CharacterVoiceBible contract.
            vb = CharacterVoiceBible(**{
                **reg["voice_bible"],
                "expected_f0_band_hz": tuple(reg["voice_bible"]["expected_f0_band_hz"]),
                "line_directions": tuple(reg["voice_bible"]["line_directions"]),
            })
            self.assertTrue(vb.synthetic_only)
        # Distinct prompts and F0 bands across registers sharing the same DNA.
        self.assertNotEqual(
            bank["registers"]["soft_intimate"]["anchor_design_prompt"],
            bank["registers"]["bright_expressive"]["anchor_design_prompt"],
        )
        self.assertLess(
            bank["registers"]["soft_intimate"]["f0_band_hz"][1],
            bank["registers"]["bright_expressive"]["f0_band_hz"][1],
        )
        json.dumps(bank, ensure_ascii=False, allow_nan=False)

        sr = 24000
        good = _synth_syllabic_voice(145.0, syllable_count=8, sr=sr, vibrato_st=4.2, with_pauses=True)
        flat = _synth_syllabic_voice(145.0, syllable_count=8, sr=sr, vibrato_st=0.0, with_pauses=False)
        clipped = np.clip(good * 6.0, -1.0, 1.0)
        s_good = score_ssr_audition_take(
            good, sr, expected_f0_band_hz=(110.0, 185.0), expected_text="你看这根秒针动了", take_id="good"
        )
        s_flat = score_ssr_audition_take(
            flat, sr, expected_f0_band_hz=(110.0, 185.0), take_id="flat"
        )
        s_clip = score_ssr_audition_take(
            clipped, sr, expected_f0_band_hz=(110.0, 185.0), take_id="clipped"
        )
        self.assertGreater(s_good["total_score"], s_flat["total_score"])
        self.assertGreater(s_good["total_score"], s_clip["total_score"])
        self.assertTrue(s_good["passed_hard_gates"])
        self.assertFalse(s_clip["passed_hard_gates"])
        self.assertIn(s_good["tier"], ("SSR", "SR"))

        pool = rank_ssr_audition_pool(
            [("flat", flat), ("clipped", clipped), ("good", good)],
            sr,
            expected_f0_band_hz=(110.0, 185.0),
        )
        self.assertEqual(pool["winner_take_id"], "good")
        self.assertEqual(pool["biometric_clones"], 0)
        json.dumps(pool, ensure_ascii=False, allow_nan=False)

    def test_10_condition_prosody_regression_matrix(self) -> None:
        matrix = build_prosody_regression_matrix(language="zh", speaker_id="watchmaker")
        self.assertEqual(len(matrix), 10)
        rep_text = run_prosody_regression_matrix(matrix)
        self.assertEqual(rep_text["total_conditions"], 10)
        self.assertEqual(rep_text["passed_count"], 10)
        self.assertTrue(rep_text["all_passed"])
        self.assertEqual(rep_text["biometric_clones"], 0)
        json.dumps(rep_text, ensure_ascii=False, allow_nan=False)

        # Also exercise with a deterministic pure-NumPy synth_fn hook.
        def _fake_synth(cond: dict) -> tuple[np.ndarray, int]:
            lo, hi = cond["expected_f0_band_hz"]
            mid = 0.5 * (float(lo) + float(hi))
            n_syl = max(4, len([c for c in cond["raw_text"] if "\u4e00" <= c <= "\u9fff"]))
            return _synth_syllabic_voice(mid, syllable_count=n_syl, sr=24000, vibrato_st=4.0), 24000

        rep_audio = run_prosody_regression_matrix(matrix, synth_fn=_fake_synth)
        self.assertEqual(rep_audio["mode"], "audio_and_text_matrix")
        self.assertEqual(rep_audio["total_conditions"], 10)
        self.assertTrue(rep_audio["all_passed"])
        json.dumps(rep_audio, ensure_ascii=False, allow_nan=False)

        # Verify English 10-condition matrix also passes cleanly.
        en_rep = run_prosody_regression_matrix(language="en", speaker_id="watchmaker_en")
        self.assertEqual(en_rep["total_conditions"], 10)
        self.assertTrue(en_rep["all_passed"])

    def test_speech_intelligibility_and_tail_truncation_audit(self) -> None:
        sr = 24000
        text = "你看这根秒针又走了"
        clean = _synth_syllabic_voice(150.0, syllable_count=9, sr=sr, truncate_tail=False)
        res_ok = audit_speech_intelligibility(clean, sr, text)
        self.assertTrue(res_ok["passed"])
        self.assertFalse(res_ok["swallowed_syllables_suspected"])
        self.assertFalse(res_ok["tail_truncated"])
        self.assertGreaterEqual(res_ok["syllable_energy_ratio"], 0.6)

        # Swallowed syllables: only 2 syllable bursts for a 9-char line.
        swallowed = _synth_syllabic_voice(150.0, syllable_count=2, sr=sr, truncate_tail=False)
        res_sw = audit_speech_intelligibility(swallowed, sr, text)
        self.assertFalse(res_sw["passed"])
        self.assertTrue(res_sw["swallowed_syllables_suspected"])
        self.assertIn("swallowed_syllables_suspected", res_sw["defects"])

        # Tail truncation: cut right in the middle of the final active syllable.
        clipped_tail = _synth_syllabic_voice(150.0, syllable_count=9, sr=sr, truncate_tail=True)
        res_tail = audit_speech_intelligibility(clipped_tail, sr, text)
        self.assertFalse(res_tail["passed"])
        self.assertTrue(res_tail["tail_truncated"])
        self.assertIn("tail_truncated", res_tail["defects"])

        # Optional local asr_fn hook (match vs mismatch).
        res_asr_ok = audit_speech_intelligibility(clean, sr, text, asr_fn=lambda wav, rate: "你看这根秒针又走了")
        self.assertTrue(res_asr_ok["asr_checked"])
        self.assertEqual(res_asr_ok["asr_cer"], 0.0)
        self.assertTrue(res_asr_ok["passed"])

        res_asr_bad = audit_speech_intelligibility(clean, sr, text, asr_fn=lambda wav, rate: "完全不相关的句子")
        self.assertFalse(res_asr_bad["passed"])
        self.assertIn("asr_transcript_mismatch", res_asr_bad["defects"])
        json.dumps(res_asr_bad, ensure_ascii=False, allow_nan=False)

    def test_r19_speaker_role_alignment_watchmaker_vs_black_cat(self) -> None:
        wish_zh = "老钟表匠对黑猫低语，窗边停摆的怀表开始走动"
        self.assertEqual(infer_speaking_protagonist(wish_zh), "老钟表匠")
        al = resolve_speaker_role_alignment("黑猫", wish_zh)
        self.assertEqual(al["speaker_id"], "老钟表匠")
        self.assertEqual(al["listener_id"], "黑猫")
        self.assertEqual(al["alignment_reason"], "recipient_realigned_to_speaker")

        wish_en = "An old watchmaker speaks quietly to a black cat beside a stopped clock"
        self.assertIn("watchmaker", infer_speaking_protagonist(wish_en).lower())
        al_en = resolve_speaker_role_alignment("black cat", wish_en)
        self.assertIn("watchmaker", al_en["speaker_id"].lower())

        # Genuine talking-cat wish keeps black cat as speaker.
        wish_cat = "黑猫对着麦克风撒娇说音量还稳吗"
        self.assertEqual(infer_speaking_protagonist(wish_cat), "黑猫")

        # Full offline IR compilation keeps watchmaker as speaker_id (never "黑猫").
        spec = parse_wish(wish_zh)
        ledger = WorldStateLedger()
        anchors = ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
        div = generate_divergent_concepts(spec, k=5)
        ir = compile_director_ir(
            spec, div.winner, cast_anchors=anchors, strict_anti_ai=True, world_ledger=ledger, offline_story=True
        )
        self.assertIn("钟表匠", ir.blocks[0].speaker_id)
        self.assertNotEqual(ir.blocks[0].speaker_id, "黑猫")

    def test_live_writer_scene_craft_validation_and_fallback(self) -> None:
        wish_zh = "老钟表匠对黑猫低语，窗边停摆的怀表开始走动"
        spec = parse_wish(wish_zh)

        good_payload = json.dumps({
            "dialogue_lines": [
                {"block_index": 0, "speaker": "黑猫", "emotion": "calm", "text": "秒针又跳了一下。", "subtext": "确认时间异常"},
                {"block_index": 1, "speaker": "老钟表匠", "emotion": "curious", "text": "你刚才也听见了吗？", "subtext": "试探同伴反应"},
                {"block_index": 2, "speaker": "老钟表匠", "emotion": "warm", "text": "把门窗合稳吧。", "subtext": "收束安静气氛"},
            ],
            "foley_cues": [
                {"time_s": 1.2, "kind": "latch_click", "gain_db": -16.0, "contact_surface": "brass_watch", "contact_frame": 28},
                {"time_s": 3.4, "kind": "footstep_soft", "gain_db": -18.0, "contact_surface": "wood_floor"},
            ],
            "ma_pockets": [
                {"start_s": 2.1, "end_s": 2.6, "reason": "listen_to_watch"},
            ],
        }, ensure_ascii=False, allow_nan=False)
        live_writer = _MockLiveCraftWriter(good_payload)

        # Direct StoryRoom call with offline_story=False parses live cues cleanly.
        script = run_story_room(spec, writer=live_writer, offline_story=False)
        self.assertEqual(script.scene_details_source, "live_local_writer")
        self.assertEqual(len(script.foley_cues), 2)
        self.assertEqual(len(script.ma_pockets), 1)
        self.assertIn("钟表匠", script.dialogue_turns[0].speaker)

        # Full DirectorIR compile with offline_story=False injects validated cues & realigns speaker.
        ledger = WorldStateLedger()
        anchors = ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
        div = generate_divergent_concepts(spec, k=5)
        ir = compile_director_ir(
            spec, div.winner, cast_anchors=anchors, writer=live_writer, offline_story=False, world_ledger=ledger
        )
        self.assertGreaterEqual(len(live_writer.complete_calls), 1)
        self.assertEqual(ir.story_script["scene_details_source"], "live_local_writer")
        self.assertEqual(len(ir.story_script["foley_cues"]), 2)
        self.assertEqual(len(ir.story_script["ma_pockets"]), 1)
        self.assertEqual(ir.blocks[0].dialogue_zh, "秒针又跳了一下。")
        self.assertIn("钟表匠", ir.blocks[0].speaker_id)

        # Invalid JSON, forbidden foley, out-of-range ma pocket, and Anti-AI slop fall back cleanly.
        bad_anti_ai = json.dumps({
            "dialogue_lines": [{"block_index": 0, "speaker": "老钟表匠", "text": "仿佛时间停住了，综上所述。"}],
            "foley_cues": [],
            "ma_pockets": [],
        }, ensure_ascii=False, allow_nan=False)
        bad_foley = json.dumps({
            "dialogue_lines": [{"block_index": 0, "speaker": "老钟表匠", "text": "表走了。"}],
            "foley_cues": [{"time_s": 0.5, "kind": "air_swing", "gain_db": -16.0, "contact_surface": "air"}],
            "ma_pockets": [],
        }, ensure_ascii=False, allow_nan=False)
        bad_pocket = json.dumps({
            "dialogue_lines": [{"block_index": 0, "speaker": "老钟表匠", "text": "表走了。"}],
            "foley_cues": [],
            "ma_pockets": [{"start_s": 4.0, "end_s": 3.0}],
        }, ensure_ascii=False, allow_nan=False)
        for bad_raw in ("not json at all", bad_anti_ai, bad_foley, bad_pocket):
            fb = request_live_scene_craft_payload(
                _MockLiveCraftWriter(bad_raw),
                wish_zh,
                block_count=4,
                total_duration_s=20.0,
            )
            self.assertEqual(fb["source"], "deterministic_fallback")
            self.assertEqual(fb["dialogue_lines"], [])
            self.assertTrue(len(fb["errors"]) >= 1)

        # Deterministic fallback writer is never invoked.
        w_fb = _MockFallbackWriter()
        fb_skip = request_live_scene_craft_payload(w_fb, wish_zh, block_count=4, total_duration_s=20.0)
        self.assertFalse(w_fb.called)
        self.assertEqual(fb_skip["source"], "deterministic_fallback")

    def test_ast_hygiene_heavy_imports_and_allow_nan_false(self) -> None:
        banned = {"torch", "diffusers", "qwen_tts", "soundfile", "onnxruntime", "cv2"}
        targets = [
            REPO_ROOT / "koma_h3" / "audio_acting" / "acting_dynamics.py",
            REPO_ROOT / "koma_h3" / "audio_acting" / "__init__.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_intent_parser_core.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_story_room_runner.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_director_ir_compiler.py",
            REPO_ROOT / "tests" / "test_wave_h_voice_craft.py",
        ]
        for path in targets:
            raw_bytes = path.read_bytes()
            self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM forbidden in {path.name}")
            self.assertNotIn(b"\r\n", raw_bytes, f"CRLF forbidden in {path.name}")
            tree = ast.parse(raw_bytes.decode("utf-8"), filename=str(path))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], banned, f"Top-level import {alias.name} in {path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned, f"Top-level import {node.module} in {path.name}")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                    and node.func.attr in ("dump", "dumps")
                ):
                    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                    self.assertIn("allow_nan", kw, f"Missing allow_nan=False in {path.name}:{node.lineno}")
                    self.assertIsInstance(kw["allow_nan"], ast.Constant)
                    self.assertIs(kw["allow_nan"].value, False, f"allow_nan must be False in {path.name}:{node.lineno}")


if __name__ == "__main__":
    unittest.main()
