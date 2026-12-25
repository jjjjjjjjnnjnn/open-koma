# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for open-koma Wave 4 (0.5.8.dev0): DramaArchitect, CinemaDirectorGrammar, ref craft gate & 8-axis critic."""
from __future__ import annotations

import json, math, os, subprocess, sys, unittest
from pathlib import Path
import numpy as np

from koma_h3.v3.brain import (
    CharacterSubtextBible, CharacterVoiceProfile, DramaArchitect,
    QDCreativeBrain, SubtextDialogueTurn, audit_subtext_dialogue_bible,
)
from koma_h3.v3.continuity import (
    ALL_CRITIC_AXES, CRITIC_AXES, DIRECTOR_CRITIC_AXES, CinemaShotPlan,
    SceneFloorplanLock, apply_wave4_dialogue_ma_and_room_mix,
    audit_action_dialogue_contradiction, audit_audio_gravity_and_space,
    audit_cinema_grammar, audit_cut_transition_smoothness,
    audit_ma_silence_pocket, audit_ref_image_craft,
    build_draft_review_packet, build_qwen_omni_critic_prompt,
    evaluate_whole_film_release, parse_multimodal_critic_response,
)
from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request
from koma_h3.v3.ir import STYLE_PRESETS, ShotNodeV3, assert_backend_allowed

REPO_ROOT = Path(__file__).resolve().parents[1]


def _strict(payload: object) -> str:
    txt = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(txt, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
    return txt


def _r31_chars() -> tuple[CharacterVoiceProfile, CharacterVoiceProfile]:
    return (
        CharacterVoiceProfile("lin_you", "林悠", "teen", (265.0, 315.0), "fast_defensive", "短句嘴硬", "故作冷淡", "确认对方是否等自己", "bright nimble 17yo teen voice"),
        CharacterVoiceProfile("shen_xing", "沈星", "young_adult", (195.0, 235.0), "lazy_teasing", "反问拖拍", "散漫看戏", "顺手把热饮塞给对方", "cool airy lower-mid 18yo voice"),
    )


def _r31_bible() -> CharacterSubtextBible:
    turns = (
        SubtextDialogueTurn("T01", "S02", "lin_you", "shen_xing", "这么晚还赖在这，你不冷啊？", "你明明知道我会下楼找你。", "probe"),
        SubtextDialogueTurn("T02", "S02", "shen_xing", "lin_you", "这话该我问你吧，拖鞋都没换。", "你在家等不及才跑出来的吧。", "tease"),
        SubtextDialogueTurn("T03", "S03", "lin_you", "shen_xing", "路过买热可可不行吗？少管我。", "被看穿了，别再盯着我笑了。", "counter_attack"),
        SubtextDialogueTurn("T04", "S04", "shen_xing", "lin_you", "热可可二十分钟前就卖完了……你再怎么按，它也不会掉。", "别嘴硬了，看我兜里留了什么。", "deadpan_trap"),
        SubtextDialogueTurn("T05", "S05", "shen_xing", "lin_you", "最后一罐，替你捂在兜里半天了。", "一直在等你，别冻着手。", "drop_guard_reveal", pre_line_ma_s=0.28, is_polarity_turn=True),
        SubtextDialogueTurn("T06", "S06", "lin_you", "shen_xing", "……那你早点说啊，害我白跑一趟。", "好吧我开心死了，再待会儿。", "drop_guard_reveal"),
    )
    return CharacterSubtextBible("r31_neon", "凌晨两点半的退币口", "嘴硬试探 vs 散漫宠溺", _r31_chars(), turns, "guarded_deflection", "tender_reveal", "T05", "热可可罐")


class TestWave4DramaArchitect(unittest.TestCase):
    def test_valid_r31_bible_and_architect_fallback_pass(self) -> None:
        rep = audit_subtext_dialogue_bible(_r31_bible())
        self.assertIs(rep["passed"], True, rep)
        self.assertEqual(rep["defects"], [])
        self.assertGreaterEqual(rep["max_f0_gap_hz"], 40.0)
        self.assertGreaterEqual(rep["ma_before_turn_s"], 0.25)
        _strict(rep)

        arch = DramaArchitect()
        fb_bible, fb_rep = arch.draft_two_hander("午夜自动贩卖机热饮罐斗嘴", style_preset_id="neon_night_cel", seed=7)
        self.assertIs(fb_rep["passed"], True, fb_rep)
        self.assertEqual(fb_rep["writer_mode"], "offline_drama")
        self.assertNotIn("怀表", _strict(fb_bible.to_dict()))
        self.assertEqual(CharacterSubtextBible.from_dict(fb_bible.to_dict()).to_dict(), fb_bible.to_dict())

    def test_rejects_ai_slop_monologue_weak_subtext_no_ma_and_flat_pitch(self) -> None:
        close_chars = (
            CharacterVoiceProfile("a", "甲", "adult", (200.0, 220.0), "flat", "停顿", "冷静", "赢", "voice a"),
            CharacterVoiceProfile("b", "乙", "adult", (205.0, 225.0), "flat", "停顿", "冷静", "赢", "voice b"),
        )
        bad_turns = (
            SubtextDialogueTurn("T01", "S02", "a", "b", "这不是巧合，而是旧屋不会圆谎呢。", "这不是巧合，而是旧屋不会圆谎呢。", "probe"),
            SubtextDialogueTurn("T02", "S03", "a", "b", "这意味着我必须把今天这一整段全部讲清楚直到你终于理解为止。", "讲清楚。", "stall"),
            SubtextDialogueTurn("T03", "S04", "a", "b", "说白了，你就是害怕呢。", "说白了你就是害怕。", "deadpan_trap"),
            SubtextDialogueTurn("T04", "S05", "a", "b", "总而言之，时间会证明。", "时间会证明。", "drop_guard_reveal", pre_line_ma_s=0.0, is_polarity_turn=True),
        )
        bad_bible = CharacterSubtextBible("bad", "p", "t", close_chars, bad_turns, "before", "after", "T04", "x")
        rep = audit_subtext_dialogue_bible(bad_bible)
        self.assertIs(rep["passed"], False)
        for code in ("ai_slop_or_epigram_detected", "single_clause_bloat", "weak_subtext_gap", "single_speaker_monologue", "insufficient_speaker_alternation", "missing_ma_silence_before_turn"):
            self.assertIn(code, rep["defects"])
        # Flat pitch gap caught when two speakers speak
        two_spk_turns = (
            bad_turns[0],
            SubtextDialogueTurn("T02", "S03", "b", "a", "别急。", "你在慌。", "deflect"),
            bad_turns[2],
            SubtextDialogueTurn("T04", "S05", "b", "a", "算了。", "退一步。", "drop_guard_reveal", pre_line_ma_s=0.25, is_polarity_turn=True),
        )
        flat_rep = audit_subtext_dialogue_bible(CharacterSubtextBible("flat", "p", "t", close_chars, two_spk_turns, "b", "a", "T04", "x"))
        self.assertIn("insufficient_voice_pitch_contrast", flat_rep["defects"])


class TestWave4CinemaGrammarAndRefCraft(unittest.TestCase):
    def test_cinema_grammar_passes_r31_and_catches_r30_defects(self) -> None:
        good_plans = (
            CinemaShotPlan("S01", "TITLE", "static_hold", "center", "none", 1.5, edit_in_bridge="j_cut", audio_bridge_ms=-250),
            CinemaShotPlan("S02", "WS", "static_hold", "two_shot", "look_right", 5.6, acting_business="Lin stops and kicks a pebble", listener_uke_reaction="Shen smirks lazily", dialogue_text="你不冷啊？"),
            CinemaShotPlan("S03", "OTS_A", "static_hold", "screen-left", "look_right", 4.2, acting_business="Lin jabs cocoa button with puffed cheeks", listener_uke_reaction="Shen shoulder shifts", dialogue_text="少管我。"),
            CinemaShotPlan("S04", "OTS_B", "static_hold", "screen-right", "look_left", 5.6, acting_business="Shen taps red sold-out lamp", listener_uke_reaction="Lin shoulder stiffens", edit_in_bridge="l_cut", audio_bridge_ms=250, dialogue_text="早卖完了。"),
            CinemaShotPlan("S05", "INSERT", "rack_focus", "center", "look_down_prop", 4.9, acting_business="Shen presses warm red can to Lin's cheek", listener_uke_reaction="Lin freezes and blinks", edit_in_bridge="match_on_action", pre_line_ma_s=0.28, dialogue_text="替你捂热了。"),
            CinemaShotPlan("S06", "ECU", "slow_push_in", "two_shot", "look_right", 5.6, acting_business="Lin hugs warm can and steals upward glance", listener_uke_reaction="Shen pops tab smiling", is_closing_shot=True, closing_micro_motion="hair stirs in night breeze and steam curls"),
        )
        ok = audit_cinema_grammar(good_plans)
        self.assertIs(ok["passed"], True, ok)
        self.assertIn("OTS_A", ok["scales_used"])
        self.assertIn("OTS_B", ok["scales_used"])
        _strict(ok)

        bad_plans = (
            CinemaShotPlan("S02", "MS", "static_hold", "screen-left", "look_right", 3.0, dialogue_text="别碰怀表。", visual_prompt="少年自己按住怀表。"),
            CinemaShotPlan("S03", "OTS_A", "static_hold", "screen-left", "look_right", 3.0),
            CinemaShotPlan("S04", "OTS_B", "static_hold", "screen-right", "look_right", 3.0),
            CinemaShotPlan("S05", "MS", "static_hold", "screen-right", "look_left", 3.0, is_closing_shot=True),
        )
        bad = audit_cinema_grammar(bad_plans)
        self.assertIs(bad["passed"], False)
        for code in ("ots_eyeline_axis_mismatch", "missing_jl_or_match_bridge", "missing_acting_business", "missing_listener_uke_reaction", "action_dialogue_contradiction", "static_dead_closing_shot"):
            self.assertIn(code, bad["defects"])
        self.assertEqual(bad["contradictions"], ["S02"])
        # Stopping an offscreen hand is NOT self-contradiction
        self.assertIs(audit_action_dialogue_contradiction("别碰怀表。", "少年拦住画外对方的手腕。", "blocks offscreen hand")["passed"], True)

    def test_ref_image_craft_and_cut_transition_smoothness(self) -> None:
        h, w = 96, 160
        # Good indigo-violet yofukashi night ref with single fixture on screen-right
        good_ref = np.full((h, w, 3), (28, 22, 68), dtype=np.uint8)
        good_ref[20:42, 118:142] = (248, 235, 250)
        gr = audit_ref_image_craft(good_ref, expected_light_side="screen-right", check_night_shadow_chroma=True)
        self.assertIs(gr["passed"], True, gr)
        self.assertEqual(gr["fixture_peaks"], 1)
        _strict(gr)

        # Bad ref: double lamp fixtures, light on wrong side, crushed dead black shadows, white border strip
        bad_ref = np.zeros((h, w, 3), dtype=np.uint8)
        bad_ref[:2, :] = 255
        bad_ref[20:36, 16:32] = 250
        bad_ref[20:36, 60:76] = 250
        br = audit_ref_image_craft(bad_ref, expected_light_side="screen-right", check_night_shadow_chroma=True)
        self.assertIs(br["passed"], False)
        for code in ("double_practical_fixture_suspected", "ref_light_side_mismatch", "crushed_dead_black_shadows", "border_blowout_margin"):
            self.assertIn(code, br["defects"])

        # Cut smoothness: harsh R30-style 23->54 slam jump caught; motivated insert or smooth cut passes
        fa = np.full((h, w, 3), 23, dtype=np.uint8)
        fb = np.full((h, w, 3), 78, dtype=np.uint8)
        fb[::2, ::2] = 160
        self.assertIs(audit_cut_transition_smoothness(fa, fb)["passed"], False)
        self.assertIs(audit_cut_transition_smoothness(fa, fb, is_motivated_insert=True)["passed"], True)
        self.assertIs(audit_cut_transition_smoothness(fa, np.full((h, w, 3), 30, dtype=np.uint8))["passed"], True)


class TestWave4AcousticsEightAxisCriticAndAdapter(unittest.TestCase):
    def test_dual_voice_ma_pocket_and_unified_room_mix(self) -> None:
        sr = 48000; n = sr * 4
        t = np.arange(n, dtype=np.float64) / sr
        va = np.zeros(n, dtype=np.float64); va[int(0.2 * sr):int(1.2 * sr)] = 0.28 * np.sin(2 * math.pi * 290.0 * t[int(0.2 * sr):int(1.2 * sr)])
        vb = np.zeros(n, dtype=np.float64); vb[int(1.7 * sr):int(2.9 * sr)] = 0.28 * np.sin(2 * math.pi * 215.0 * t[int(1.7 * sr):int(2.9 * sr)])
        bgm = np.stack([0.08 * np.sin(2 * math.pi * 165.0 * t)] * 2, axis=1).astype(np.float32)
        amx = np.stack([0.004 * np.sin(2 * math.pi * 90.0 * t)] * 2, axis=1).astype(np.float32)
        fx = np.zeros((n, 2), dtype=np.float32); s0, s1 = int(2.2 * sr), int(2.25 * sr)
        fx[s0:s1] = 0.25 * np.sin(2 * math.pi * 2400.0 * t[s0:s1])[:, None]
        fp = SceneFloorplanLock("neon_alley", "front", "vending machine", "screen-right", acoustic_space_preset="night_alley", room_t60_s=0.34, room_wet_mix=0.22)
        mix, rep = apply_wave4_dialogue_ma_and_room_mix(
            np.stack([va, va], axis=1).astype(np.float32), np.stack([vb, vb], axis=1).astype(np.float32),
            fx, bgm, amx, sr, floorplan=fp, ma_pockets_s=[(1.30, 1.58)], pan_a=-0.16, pan_b=0.16,
        )
        self.assertEqual(rep["ma_pockets_applied"], 1)
        ma_ok = audit_ma_silence_pocket(mix, sr, (1.30, 1.58))
        self.assertIs(ma_ok["passed"], True, ma_ok)
        grav_ok = audit_audio_gravity_and_space(mix, sr, prop_mass_spans=[{"label": "cocoa_can", "mass_class": "light_prop", "start_s": 2.15, "end_s": 2.35}], dialogue_spans_s=[(0.3, 1.1), (1.8, 2.7)])
        self.assertIs(grav_ok["passed"], True, grav_ok)
        _strict(rep); _strict(ma_ok); _strict(grav_ok)

    def test_eight_axis_critic_aggregator_preset_and_h3_adapter(self) -> None:
        self.assertIn("neon_night_cel", STYLE_PRESETS)
        self.assertEqual(len(ALL_CRITIC_AXES), 8)
        self.assertEqual(ALL_CRITIC_AXES, CRITIC_AXES + DIRECTOR_CRITIC_AXES)
        graph = QDCreativeBrain().plan("午夜贩卖机热可可斗嘴", license_policy="apache_only", region="DE", style_override="neon_night_cel", seed=9).graph
        pkt = build_draft_review_packet(graph, draft_video_uri="drafts/r31_480p.mp4", physics_report={"overall_pass": True}, drama_bible=_r31_bible().to_dict())
        self.assertEqual(pkt["critic_axes"], list(ALL_CRITIC_AXES))
        self.assertIn("dialogue_subtext_and_voice", pkt["critic_prompt"])
        self.assertIn("cinematography_and_pacing", pkt["critic_prompt"])
        _strict(pkt)

        # Fail closed when director axes requested but missing
        four_only = {"overall_pass": True, "axis_scores": {a: {"passed": True} for a in CRITIC_AXES}, "defects": [], "targeted_patch_ops": []}
        with self.assertRaises(ValueError):
            parse_multimodal_critic_response(four_only, require_director_axes=True)
        eight_ok = {"overall_pass": True, "axis_scores": {a: {"passed": True} for a in ALL_CRITIC_AXES}, "defects": [], "targeted_patch_ops": []}
        parsed = parse_multimodal_critic_response(eight_ok, require_director_axes=True)
        self.assertIs(parsed.overall_pass, True)
        self.assertEqual(len(parsed.axis_scores), 8)

        # Whole-film aggregator enforces Wave 4 optional reports
        agg = evaluate_whole_film_release(
            {"S02": {"passed": True}}, sharpness_report={"passed": True}, audio_report={"passed": True},
            director_craft_report={"passed": False}, ma_silence_report={"passed": True}, cut_smoothness_reports=[{"passed": False}],
        )
        self.assertEqual(agg["overall_pass"], False)
        self.assertEqual(agg["failed_gates"], ["director_craft_grammar", "cut_smoothness:0"])

        # h3_adapter integrates cinema_shot_plan cleanly while license gate stays fail-closed
        with self.assertRaises(PermissionError):
            assert_backend_allowed("minimax_h3_a2", "apache_only", "DE")
        shot = ShotNodeV3("S03", "ots_banter", 107, "tier_4_pure_diffusion", "minimax_h3_a2", "Teen girl leans at vending machine under neon glow.", has_dialogue=True, speaker_id="lin_you", dialogue_text="少管我。")
        cp = CinemaShotPlan("S03", "OTS_A", "slow_push_in", "screen-left", "look_right", 4.46, acting_business="jabs cocoa button with puffed cheeks", listener_uke_reaction="other girl smirks in foreground")
        req = compile_h3_shot_request(shot, license_policy="regional_community_opt_in", region="CN", style_preset_id="neon_night_cel", cinema_shot_plan=cp)
        self.assertIs(req["cinema_plan_applied"], True)
        self.assertIn("OTS A framing", req["compiled_prompt"])
        self.assertIn("jabs cocoa button", req["compiled_prompt"])
        _strict(req)

    def test_wave4_v3_import_loads_zero_heavy_modules(self) -> None:
        probe = (
            "import sys\nimport koma_h3.v3, koma_h3.v3.brain.drama_architect, koma_h3.v3.continuity.director_craft\n"
            "heavy = ('numpy', 'torch', 'cv2', 'PIL', 'scipy', 'onnxruntime', 'insightface')\n"
            "bad = [m for m in heavy if m in sys.modules]\n"
            "assert not bad, f'heavy modules leaked: {bad}'\n"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", probe], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
