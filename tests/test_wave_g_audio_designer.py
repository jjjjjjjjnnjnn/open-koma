"""Wave G autonomous Design-Then-Lock synthetic voice & scene audio designer tests (pure CPU)."""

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

from koma_h3.audio_acting import (
    AutonomousAudioDesigner,
    score_cross_line_naturalness,
    synthesize_adaptive_scene_beds,
    synthesize_scene_acoustic_preset,
)
from koma_h3.contracts_types import CharacterVoiceBible, FORBIDDEN_BIOMETRIC_ANCHOR_TAGS, SceneAudioBlueprint
from koma_h3.runtime.executors.voice_executor import NativeVoiceSynthesisExecutor
from koma_h3.wish_brain._concept_engine import generate_divergent_concepts
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.memory.world_ledger import WorldStateLedger


def _make_sample_ir(wish: str = "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画"):
    spec = parse_wish(wish, resolution="4k", backend="wan22_apache", apache_only=True)
    ledger = WorldStateLedger()
    anchors = ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
    div = generate_divergent_concepts(spec, k=5)
    return compile_director_ir(
        spec,
        div.winner,
        cast_anchors=anchors,
        strict_anti_ai=True,
        world_ledger=ledger,
        offline_story=True,
    )


def _synth_wave(
    f0_hz: float,
    *,
    sr: int = 24000,
    duration_s: float = 2.4,
    vibrato_st: float = 2.5,
    with_pauses: bool = True,
) -> np.ndarray:
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)
    if vibrato_st > 0.0:
        # Smooth expressive pitch contour across phrases.
        contour_st = vibrato_st * (0.65 * np.sin(2.0 * math.pi * 1.1 * t) + 0.35 * np.sin(2.0 * math.pi * 2.3 * t + 0.4))
    else:
        contour_st = np.zeros(n, dtype=np.float64)
    freq = f0_hz * (2.0 ** (contour_st / 12.0))
    phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
    sig = 0.35 * np.sin(phase) + 0.14 * np.sin(2.0 * phase) + 0.06 * np.sin(3.0 * phase)
    if with_pauses:
        env = np.ones(n, dtype=np.float64)
        # Carve varied natural breathing pauses.
        for a_f, b_f in ((0.22, 0.31), (0.58, 0.72), (0.88, 0.96)):
            env[int(a_f * n) : int(b_f * n)] = 0.0
        sig *= env
    return sig.astype(np.float32)


class _MockCompleteWriter:
    writer_kind = "mock_local_llm"

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.response


class _MockProtocolWriter:
    writer_kind = "mock_story_protocol"

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[str] = []

    def draft_creative_treatment(self, wish_text: str, *, archetype_hint: str = "", reflection_notes: str = "") -> str:
        self.calls.append(wish_text)
        return self.response


class _MockFallbackWriter:
    writer_kind = "native_deterministic_fallback"

    def __init__(self) -> None:
        self.called = False

    def complete(self, prompt: str) -> str:
        self.called = True
        return "{}"


class TestWaveGAudioDesigner(unittest.TestCase):
    def test_character_voice_bible_validation(self) -> None:
        bible = CharacterVoiceBible(
            speaker_id="weasel_trickster",
            role_archetype="sly folklore trickster",
            age_years=24,
            gender_register="agile sly young tenor",
            timbre_texture="lightly smiling warm resonance",
            cadence_habit="nimble phrasing with crisp pauses",
            acoustic_space="resonant timber hall",
            anchor_design_prompt="二十四岁青年男声，表面恭谨客气，咬字灵动温润，句间留有自然气口。",
            expected_f0_band_hz=(120.0, 200.0),
            line_directions=({"line_index": 0, "delivery_note": "轻巧试探"},),
        )
        d = bible.to_dict()
        json.dumps(d, ensure_ascii=False, allow_nan=False)
        self.assertTrue(d["synthetic_only"])
        self.assertEqual(d["anchor_kind"], "self_designed_synthetic_qwen3_vd")

        # Reject synthetic_only=False
        with self.assertRaises(ValueError):
            CharacterVoiceBible(
                speaker_id="s1", role_archetype="r", age_years=20, gender_register="g",
                timbre_texture="t", cadence_habit="c", acoustic_space="a",
                anchor_design_prompt="柔和年轻合成声线。", synthetic_only=False,
            )

        # Reject biometric/clone tags in anchor_kind, speaker_id, anchor_design_prompt
        for bad_tag in sorted(FORBIDDEN_BIOMETRIC_ANCHOR_TAGS):
            with self.assertRaises(ValueError):
                CharacterVoiceBible(
                    speaker_id="s1", role_archetype="r", age_years=20, gender_register="g",
                    timbre_texture="t", cadence_habit="c", acoustic_space="a",
                    anchor_design_prompt="柔和年轻合成声线。", anchor_kind=bad_tag,
                )
        for bad_prompt in (
            "140 Hz 低沉少年声线。",
            "Warm voice around 180Hz.",
            "不要播音腔，自然松弛。",
            "Avoid harsh edges and never shout.",
            "Warm intimate voice without rasp.",
            "Calm steady voice, no vibrato.",
            "克隆真人声纹演绎。",
            "Impersonate celebrity voice warmly.",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject: {bad_prompt}"):
                CharacterVoiceBible(
                    speaker_id="s1", role_archetype="r", age_years=20, gender_register="g",
                    timbre_texture="t", cadence_habit="c", acoustic_space="a",
                    anchor_design_prompt=bad_prompt,
                )

        # Reject invalid F0 band
        with self.assertRaises(ValueError):
            CharacterVoiceBible(
                speaker_id="s1", role_archetype="r", age_years=20, gender_register="g",
                timbre_texture="t", cadence_habit="c", acoustic_space="a",
                anchor_design_prompt="自然柔和声线。", expected_f0_band_hz=(220.0, 120.0),
            )

    def test_scene_audio_blueprint_validation(self) -> None:
        bp = SceneAudioBlueprint(
            scene_summary="雨夜檐下交谈",
            acoustic_space_kind="rain_canopy",
            room_t60_s=0.28,
            wet_mix=0.11,
            brightness_db=-2.0,
            stereo_pan=-0.15,
            bgm_mood="tender_melancholic",
            bgm_bpm=72.0,
            bgm_key="F major",
            bgm_instruments=("felt_piano", "muted_cello"),
            foley_cues=({"time_s": 1.2, "kind": "footstep_soft", "gain_db": -16.0},),
            ma_pockets=({"start_s": 4.2, "end_s": 4.6},),
        )
        json.dumps(bp.to_dict(), ensure_ascii=False, allow_nan=False)

        with self.assertRaises(ValueError):
            SceneAudioBlueprint("s", "room", 0.01, 0.1, 0.0, 0.0, "m", 80.0, "C major")
        with self.assertRaises(ValueError):
            SceneAudioBlueprint("s", "room", 3.2, 0.1, 0.0, 0.0, "m", 80.0, "C major")
        with self.assertRaises(ValueError):
            SceneAudioBlueprint("s", "room", 0.3, 0.8, 0.0, 0.0, "m", 80.0, "C major")
        with self.assertRaises(ValueError):
            SceneAudioBlueprint("s", "room", 0.3, 0.1, 0.0, 1.5, "m", 80.0, "C major")
        with self.assertRaises(ValueError):
            SceneAudioBlueprint("s", "room", 0.3, 0.1, 0.0, 0.0, "m", 0.0, "C major")
        with self.assertRaises(ValueError):
            SceneAudioBlueprint("s", "room", float("nan"), 0.1, 0.0, 0.0, "m", 80.0, "C major")

    def test_live_writer_vs_offline_compositional_voice_design(self) -> None:
        designer = AutonomousAudioDesigner()

        # 1. Live writer returning JSON with stray Hz / negations gets sanitized cleanly.
        dirty_json = json.dumps({
            "role_archetype": "wry folklore courier",
            "age_years": 25,
            "gender_register": "agile tenor",
            "timbre_texture": "warm lightly smiling resonance",
            "cadence_habit": "supple breath pauses",
            "acoustic_space": "lantern-lit wooden shrine",
            "anchor_design_prompt": "二十五岁机灵青年男声，140 Hz 温暖圆润，不要播音腔，never shout，带自然轻笑。",
            "expected_f0_band_hz": [118.0, 195.0],
            "line_directions": [{"line_index": 0, "delivery_note": "轻巧带笑"}],
        }, ensure_ascii=False, allow_nan=False)
        w_live = _MockCompleteWriter(dirty_json)
        b_live = designer.design_character_voice_bible(
            "黄鼠狼讨封成财神", "weasel_01", dialogue_lines=("道长，你看我像什么？",), writer=w_live
        )
        self.assertEqual(len(w_live.calls), 1)
        self.assertEqual(b_live.role_archetype, "wry folklore courier")
        self.assertNotIn("140", b_live.anchor_design_prompt)
        self.assertNotIn("不要", b_live.anchor_design_prompt)
        self.assertNotIn("never", b_live.anchor_design_prompt.lower())

        # 2. StoryWriterProtocol writer works too.
        w_proto = _MockProtocolWriter("三十岁温厚男声，气息松弛沉稳，像晚间茶室里轻声交谈。")
        b_proto = designer.design_character_voice_bible("深夜茶室重逢", "host_01", writer=w_proto)
        self.assertEqual(len(w_proto.calls), 1)
        self.assertIn("茶室", b_proto.anchor_design_prompt)

        # 3. Deterministic fallback writer is bypassed cleanly.
        w_fb = _MockFallbackWriter()
        designer.design_character_voice_bible("清晨面包店", "baker", writer=w_fb)
        self.assertFalse(w_fb.called)

        # 4. Offline compositional: two distinct wishes/characters yield distinct bibles.
        b_satire = designer.design_character_voice_bible(
            "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画",
            "thunder_god",
            role_hint="疲惫的雷公",
            scene_context="天庭雷部大殿",
            dialogue_lines=("又是讨封的？", "这个月已经是第四百个了，卷宗堆得比云层还高。"),
        )
        b_cozy = designer.design_character_voice_bible(
            "清晨阳光里的温暖咖啡馆，少女递出刚烤好的牛角包",
            "barista_girl",
            role_hint="元气高中女生",
            scene_context="温暖小咖啡馆",
            dialogue_lines=("早上好！", "刚出炉的，趁热吃哦。"),
        )
        self.assertNotEqual(b_satire.anchor_design_prompt, b_cozy.anchor_design_prompt)
        self.assertNotEqual(b_satire.timbre_texture, b_cozy.timbre_texture)
        self.assertNotEqual(b_satire.expected_f0_band_hz, b_cozy.expected_f0_band_hz)
        self.assertNotEqual(b_satire.line_directions, b_cozy.line_directions)
        self.assertLess(b_satire.expected_f0_band_hz[1], b_cozy.expected_f0_band_hz[0])

    def test_scene_blueprint_preset_and_adaptive_beds(self) -> None:
        designer = AutonomousAudioDesigner()
        bp_hall = designer.design_scene_audio_blueprint(
            "黄鼠狼讨封成财神，天庭大殿木鱼敲响",
            scene_context="空旷木石大殿",
            duration_s=4.0,
        )
        bp_roof = designer.design_scene_audio_blueprint(
            "晚风天台上的安静告白，远方霓虹微光",
            scene_context="开阔天台晚风",
            duration_s=4.0,
        )
        self.assertGreater(bp_hall.room_t60_s, bp_roof.room_t60_s)
        self.assertNotEqual(bp_hall.bgm_key, bp_roof.bgm_key)
        self.assertNotEqual(bp_hall.bgm_bpm, bp_roof.bgm_bpm)

        preset_hall = synthesize_scene_acoustic_preset(bp_hall)
        preset_roof = synthesize_scene_acoustic_preset(bp_roof)
        self.assertAlmostEqual(preset_hall.t60_s, bp_hall.room_t60_s, places=4)
        self.assertAlmostEqual(preset_hall.wet_mix, bp_hall.wet_mix, places=4)
        self.assertGreater(preset_hall.early_taps_ms[0][0], preset_roof.early_taps_ms[0][0])

        beds_a = synthesize_adaptive_scene_beds(bp_hall, 2.0, sample_rate=16000)
        beds_b = synthesize_adaptive_scene_beds(bp_hall, 2.0, sample_rate=16000)
        for key in ("mx", "amx", "fx"):
            self.assertEqual(beds_a[key].shape, (32000, 2))
            self.assertEqual(beds_a[key].dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(beds_a[key])))
            np.testing.assert_array_equal(beds_a[key], beds_b[key])
        self.assertGreater(float(np.sqrt(np.mean(beds_a["mx"] ** 2))), 1e-4)
        self.assertGreater(float(np.sqrt(np.mean(beds_a["amx"] ** 2))), 1e-4)

        # No unprompted rain/fx when foley_cues empty or forbidden kinds passed.
        bp_silent_fx = SceneAudioBlueprint(
            scene_summary="安静室内",
            acoustic_space_kind="small_room",
            room_t60_s=0.28,
            wet_mix=0.10,
            brightness_db=-1.0,
            stereo_pan=0.0,
            bgm_mood="tender_melancholic",
            bgm_bpm=72.0,
            bgm_key="F major",
            foley_cues=({"time_s": 0.5, "kind": "air_swing", "gain_db": -12.0},),
        )
        beds_sf = synthesize_adaptive_scene_beds(bp_silent_fx, 1.5, sample_rate=16000)
        self.assertEqual(float(np.max(np.abs(beds_sf["fx"]))), 0.0)

        # Localized contact cue produces transient energy strictly near timestamp.
        bp_hit = SceneAudioBlueprint(
            scene_summary="木鱼轻响",
            acoustic_space_kind="temple_hall",
            room_t60_s=0.80,
            wet_mix=0.22,
            brightness_db=-1.0,
            stereo_pan=0.0,
            bgm_mood="wry_folk_satire",
            bgm_bpm=96.0,
            bgm_key="D minor",
            foley_cues=({"time_s": 1.0, "kind": "woodblock_tap", "gain_db": -12.0},),
        )
        beds_hit = synthesize_adaptive_scene_beds(bp_hit, 2.0, sample_rate=16000)
        self.assertEqual(float(np.max(np.abs(beds_hit["fx"][:15000]))), 0.0)
        self.assertGreater(float(np.max(np.abs(beds_hit["fx"][16000:18000]))), 0.05)

    def test_cross_line_naturalness_scoring(self) -> None:
        sr = 24000
        flat = _synth_wave(145.0, sr=sr, duration_s=2.4, vibrato_st=0.0, with_pauses=False)
        expr_a = _synth_wave(145.0, sr=sr, duration_s=2.4, vibrato_st=5.2, with_pauses=True)
        expr_b = _synth_wave(150.0, sr=sr, duration_s=2.4, vibrato_st=4.8, with_pauses=True)
        drift = _synth_wave(265.0, sr=sr, duration_s=2.4, vibrato_st=4.8, with_pauses=True)

        rep_flat = score_cross_line_naturalness([(flat, sr)], expected_f0_band_hz=(110.0, 185.0))
        rep_expr = score_cross_line_naturalness([(expr_a, sr), (expr_b, sr)], expected_f0_band_hz=(110.0, 185.0))
        rep_drift = score_cross_line_naturalness([(expr_a, sr), (drift, sr)], expected_f0_band_hz=(110.0, 185.0))

        self.assertIn(0, rep_flat["stiff_line_indices"])
        self.assertEqual(rep_expr["stiff_line_indices"], [])
        self.assertTrue(rep_expr["timbre_consistent"])
        self.assertGreater(rep_expr["naturalness_score"], rep_flat["naturalness_score"])
        self.assertFalse(rep_drift["timbre_consistent"])
        self.assertGreater(rep_drift["speaker_f0_cv"], 0.16)
        for rep in (rep_flat, rep_expr, rep_drift):
            json.dumps(rep, ensure_ascii=False, allow_nan=False)

    def test_native_voice_executor_dry_run_and_worker_ast(self) -> None:
        ir = _make_sample_ir()
        exec_v = NativeVoiceSynthesisExecutor(design_then_lock=True, audition_takes=3)
        rep = exec_v.execute_voice(ir, dry_run=True)
        self.assertEqual(rep.status, "plan_only")
        vp = rep.artifacts["voice_plan"]
        self.assertTrue(vp["design_then_lock"])
        self.assertEqual(vp["voice_design_mode"], "two_stage_design_then_lock")
        self.assertEqual(vp["audition_takes"], 3)
        self.assertIn("voice_bible", vp)
        self.assertIn("scene_blueprint", vp)
        self.assertTrue(vp["voice_bible"]["synthetic_only"])
        self.assertEqual(rep.metrics["biometric_clones"], 0)
        json.dumps(rep.to_dict(), ensure_ascii=False, allow_nan=False)

        # Verify real importable TTS worker module parses cleanly and uses exact Qwen3-TTS Design-Then-Lock API.
        worker_src = (REPO_ROOT / "koma_h3" / "_workers" / "tts_worker.py").read_text(encoding="utf-8")
        ast.parse(worker_src, filename="koma_h3/_workers/tts_worker.py")
        for token in (
            "local_files_only=True",
            "generate_voice_design",
            "create_voice_clone_prompt",
            "ref_audio=",
            "ref_text=",
            "x_vector_only_mode=False",
            "generate_voice_clone",
            "allow_nan=False",
            "empty_cache()",
        ):
            self.assertIn(token, worker_src)

    def test_zero_top_level_heavy_imports_and_allow_nan_false(self) -> None:
        banned = {"torch", "diffusers", "qwen_tts", "soundfile", "onnxruntime", "cv2"}
        targets = [
            REPO_ROOT / "koma_h3" / "contracts_types" / "__init__.py",
            REPO_ROOT / "koma_h3" / "audio_acting" / "acting_dynamics.py",
            REPO_ROOT / "koma_h3" / "audio_acting" / "stem_beds.py",
            REPO_ROOT / "koma_h3" / "audio_acting" / "__init__.py",
            REPO_ROOT / "koma_h3" / "runtime" / "executors" / "__init__.py",
        ]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, banned, f"Top-level import {top} in {path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, banned, f"Top-level import {top} in {path.name}")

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
