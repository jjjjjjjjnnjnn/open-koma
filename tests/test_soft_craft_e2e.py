"""End-to-end offline CPU tests for Soft-Craft StoryRoom, ShotDirector, G6 Critic, and WorldMem."""

from __future__ import annotations

import ast
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.contracts_types import CreativeModelProfile, StoryWriterProtocol
from koma_h3.critic.temporal_audit import parse_freezedetect_log
from koma_h3.critic.story_critic import evaluate_story_and_directing, run_autonomous_story_loop
from koma_h3.wish_brain.cast_world_vault import CastWorldVault
from koma_h3.wish_brain._concept_engine import generate_divergent_concepts
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._shot_director_optics import export_planned_hold_windows
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots
from koma_h3.wish_brain._story_room_llm import OpenAICompatibleCreativeWriter, select_creative_model
from koma_h3.wish_brain._story_room_models import SetupPayoffLink, StoryScript
from koma_h3.wish_brain._story_room_parser import parse_freeform_creative_draft
from koma_h3.wish_brain._story_room_runner import run_story_room
from koma_h3.memory.world_ledger import WorldStateLedger, WorldStateSnapshot

_WEASEL_WISH = "黄鼠狼讨封成财神导致雷公多了四百个同行，国风怪谈讽刺动画"
_CAT_POV_WISH = "傲娇黑猫娘举着麦克风贴脸互动，竖屏治愈"
_OFFICE_WISH = "打工人摸鱼反差五星角色前瞻，快节奏搞笑"
_RAIN_LEAK_TOKENS = ("雨伞", "umbrella", "雨夜", "走廊", "corridor")


class _ScriptedDefectThenCleanWriter:
    """Fake StoryWriterProtocol returning a defective draft once, then a clean revision."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.rewrite_notes_seen: list[str] = []

    @property
    def writer_kind(self) -> str:
        return "scripted_test_writer"

    def draft_creative_treatment(
        self,
        wish_text: str,
        *,
        archetype_hint: str = "",
        reflection_notes: str = "",
    ) -> str:
        del wish_text, archetype_hint, reflection_notes
        self.calls.append("draft")
        return (
            "【标题】雨夜走廊里的讨封雨伞\n"
            "【主题】仿佛命运的安排，黄鼠狼在雨夜走廊突然怔住了。\n"
            "【冲突】黄鼠狼撑着雨伞走过走廊找雷公。\n"
            "【道具】红灯笼，雨伞\n"
            "【伏笔】开场雨伞滴水。\n"
            "【反转】原来不是雷公，而是雨夜幽灵。\n"
            "【高潮】黄鼠狼瞬间收起雨伞。\n"
            "【台词】这把雨伞借你；别站在走廊里。\n"
            "【节拍】\n"
            "- 雨夜走廊开场。\n"
            "- 撑着雨伞讨封。\n"
            "- 雷公突然出现。\n"
            "- 走廊灯灭收尾。\n"
            "【结局】雨伞留在青石上。\n"
        )

    def rewrite_with_editorial_notes(
        self,
        draft_text: str,
        editorial_notes: str,
    ) -> str:
        del draft_text
        self.calls.append("rewrite")
        self.rewrite_notes_seen.append(editorial_notes)
        return (
            "【标题】黄鼠狼封神册\n"
            "【主题】一句随口应付，把山庙门槛挤成早集。\n"
            "【冲突】黄鼠狼蹲在青石阶讨封，雷公翻开名册却多出四百个同行。\n"
            "【道具】红印折扇，铜铃名册\n"
            "【伏笔】香炉边早摆着一摞空白腰牌。\n"
            "【反转】雷公没打雷，反手发了四百张排班条。\n"
            "【高潮】黄鼠狼接过铜铃名册，木门外排满新晋财神。\n"
            "【台词】您瞧我像什么；排后头领号去；行吧，香火平分。\n"
            "【节拍】\n"
            "- 黄鼠狼在旧村青石阶拱手讨封。\n"
            "- 雷公掀开名册核对行号。\n"
            "- 院外队伍挤到门槛边。\n"
            "- 排班条发完，黄鼠狼愣住抱铃收尾。\n"
            "【结局】红印折扇盖在名册最后一页。\n"
        )


def _script_and_shots_corpus(script: StoryScript, shots: tuple) -> str:
    parts = [
        script.title,
        script.logline,
        script.theme_thesis,
        *script.active_props,
        *(b.summary for b in script.beats),
        *(b.visual_action for b in script.beats),
        *(b.setting_anchor for b in script.beats),
        *(d.surface_text for d in script.dialogue_turns),
        *(s.staging.foreground_occluder for s in shots),
        *(s.staging.midground_action for s in shots),
        *(s.staging.background_story_payoff for s in shots),
    ]
    return " ".join(str(p or "") for p in parts)


class TestSoftCraftE2E(unittest.TestCase):
    def test_select_creative_model_and_unconstrained_payload(self) -> None:
        pool_a = [
            "qwen2.5-coder:7b",
            "deepseek-math-7b",
            "nomic-embed-text",
            "whisper-large-v3",
            "gemma3:12b-it",
        ]
        self.assertEqual(select_creative_model(pool_a), "gemma3:12b-it")

        pool_b = [
            "qwen2.5-coder:7b",
            "deepseek-math-7b",
            "qwen3-creative-8b",
            "nomic-embed-text",
        ]
        self.assertEqual(select_creative_model(pool_b), "qwen3-creative-8b")
        self.assertIsNone(select_creative_model(["nomic-embed-text", "whisper-large-v3"]))

        profile = CreativeModelProfile()
        writer = OpenAICompatibleCreativeWriter(
            "http://127.0.0.1:1234/v1",
            "gemma3:12b-it",
            profile=profile,
        )
        self.assertIsInstance(writer, StoryWriterProtocol)
        payload = writer.build_request_payload([{"role": "user", "content": "写个冷幽默寓言。"}])
        self.assertAlmostEqual(payload["temperature"], 0.90, places=4)
        self.assertAlmostEqual(payload["top_p"], 0.92, places=4)
        self.assertAlmostEqual(payload["min_p"], 0.05, places=4)
        self.assertAlmostEqual(payload["repeat_penalty"], 1.08, places=4)
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)
        self.assertNotIn("response_format", payload)

    def test_parse_freeform_creative_draft_bracket_markdown_and_bullets(self) -> None:
        messy_zh = (
            "这是一段随意开场说明\n"
            "【标题】 《黄鼠狼排班表》\n"
            "【主题】 越装体面，破绽越响。\n"
            "【道具】红灯笼、折扇, 铜铃\n"
            "【伏笔】\n"
            "- 门角叠着空白腰牌\n"
            "- 雷公桌上茶已见底\n"
            "【反转】 不是罚雷，而是派班。\n"
            "【高潮】 四百张号码纸飞满石阶。\n"
            "【台词】\n"
            "1. 您瞧我像啥？\n"
            "2. 别插队，往后站。\n"
            "【节拍】\n"
            "- 讨封起手；核对名册\n"
            "- 队伍露馅\n"
            "【结局】折扇啪地合上。\n"
        )
        parsed = parse_freeform_creative_draft(messy_zh)
        self.assertEqual(parsed["title"], "黄鼠狼排班表")
        self.assertIn("越装体面", parsed["theme_thesis"])
        self.assertEqual(len(parsed["setups"]), 2)
        self.assertIn("不是罚雷", parsed["reversal"])
        self.assertEqual(len(parsed["dialogue_lines"]), 2)
        self.assertEqual(parsed["props"], ["红灯笼", "折扇", "铜铃"])
        self.assertGreaterEqual(len(parsed["beats"]), 3)

        md_fallback = (
            "## Title: Office Trophy\n"
            "**Theme:** Big trailer energy hides tiny shortcuts.\n"
            "## Setups\n"
            "- Staff badge clipped upside down\n"
            "## Twist\n"
            "The golden lever is just a mute button.\n"
            "## Dialogue\n"
            "* Ready for launch.\n"
            "* Keep it quiet.\n"
            "## Beats\n"
            "- Golden entrance\n"
            "- Fluorescent reality check\n"
        )
        parsed_md = parse_freeform_creative_draft(md_fallback)
        self.assertTrue(parsed_md["title"])
        self.assertIn("mute button", parsed_md["reversal"])
        self.assertEqual(len(parsed_md["dialogue_lines"]), 2)
        self.assertGreaterEqual(len(parsed_md["beats"]), 2)

    def test_three_non_rain_wishes_story_and_directing(self) -> None:
        # 1. Folklore irony satire (zero rain/umbrella/corridor leakage)
        w_spec = parse_wish(_WEASEL_WISH)
        w_script, w_shots, w_report = run_autonomous_story_loop(w_spec, max_rewrites=3, offline_only=True)
        self.assertEqual(w_script.archetype, "folklore_irony_satire")
        self.assertTrue(w_report["passed"], w_report)
        w_corpus = _script_and_shots_corpus(w_script, w_shots).lower()
        for tok in _RAIN_LEAK_TOKENS:
            self.assertNotIn(tok, w_corpus, f"Unexpected rain/corridor leak {tok!r} in folklore wish")

        # 2. Intimate POV micro-acting (locked POV stage + microphone prop carried in WorldMem)
        c_spec = parse_wish(_CAT_POV_WISH)
        c_script, c_shots, c_report = run_autonomous_story_loop(c_spec, max_rewrites=3, offline_only=True)
        self.assertEqual(c_script.archetype, "intimate_pov_micro_acting")
        self.assertTrue(c_report["passed"], c_report)
        self.assertTrue(all(s.eyeline_axis == "direct_lens_pov" for s in c_shots))
        self.assertTrue(any("麦克风" in p or "mic" in p.lower() for p in c_script.active_props))
        mic_prop = next(p for p in c_script.active_props if "麦克风" in p or "mic" in p.lower())
        ledger = WorldStateLedger()
        for idx, shot in enumerate(c_shots):
            ledger.advance_block(
                f"block_{idx + 1:02d}",
                reason="initial_pov" if idx == 0 else "carry_pov_prop",
                location="pastel_desk",
                camera_pose_slug=shot.camera_move_slug,
                active_props=(mic_prop,),
                lighting_key=shot.color_script.palette_name,
                timestamp_s=float(idx * 4),
            )
        self.assertTrue(ledger.validate_continuity()["valid"])
        self.assertTrue(all(mic_prop in snap.active_props for snap in ledger.snapshots))

        # 3. Absurd workplace inversion (distinct gold -> grey ColorScript drop)
        o_spec = parse_wish(_OFFICE_WISH)
        o_script, o_shots, o_report = run_autonomous_story_loop(o_spec, max_rewrites=3, offline_only=True)
        self.assertEqual(o_script.archetype, "absurd_workplace_inversion")
        self.assertTrue(o_report["passed"], o_report)
        o_hexes = [s.color_script.dominant_hex.upper() for s in o_shots]
        self.assertGreaterEqual(len(set(o_hexes)), 2, f"Expected gold->grey shift, got {o_hexes}")
        self.assertEqual(o_hexes[0], "#C99A3B")
        self.assertTrue(any(hx in ("#9AA1A6", "#B5ADA0") for hx in o_hexes[1:]), f"Missing grey drop in {o_hexes}")

        # Verify distinct ColorScript palettes across the 3 archetypes.
        pal_w = {s.color_script.palette_name for s in w_shots}
        pal_c = {s.color_script.palette_name for s in c_shots}
        pal_o = {s.color_script.palette_name for s in o_shots}
        self.assertNotEqual(pal_w, pal_c)
        self.assertNotEqual(pal_w, pal_o)
        self.assertNotEqual(pal_c, pal_o)

    def test_three_non_rain_wishes_director_ir_integration(self) -> None:
        vault = CastWorldVault(seed_defaults=True)
        cases = (
            (_WEASEL_WISH, "folklore_irony_satire"),
            (_CAT_POV_WISH, "intimate_pov_micro_acting"),
            (_OFFICE_WISH, "absurd_workplace_inversion"),
        )
        for wish_text, expected_arch in cases:
            spec = parse_wish(wish_text)
            anchors = vault.resolve_cast(spec.cast_ids, include_worlds=True)
            winner = generate_divergent_concepts(spec, k=5).winner
            ledger = WorldStateLedger(vault=vault)
            ir = compile_director_ir(
                spec,
                winner,
                cast_anchors=anchors,
                world_ledger=ledger,
                offline_story=True,
            )
            ir_dict = ir.to_dict()
            self.assertIn("story_script", ir_dict)
            self.assertIn("color_script", ir_dict)
            self.assertIn("planned_holds", ir_dict)
            self.assertIn("story_critic", ir_dict)
            self.assertEqual(ir_dict["story_script"]["archetype"], expected_arch)
            self.assertTrue(ir_dict["story_critic"]["passed"], ir_dict["story_critic"])
            for section_key in ("story_script", "blocks", "cast_anchors"):
                blob = json.dumps(ir_dict[section_key], ensure_ascii=False).lower()
                for tok in _RAIN_LEAK_TOKENS:
                    self.assertNotIn(tok, blob, f"Rain leak {tok!r} in DirectorIR.{section_key} for {expected_arch}")
            if expected_arch == "intimate_pov_micro_acting":
                self.assertTrue(
                    any("麦克风" in p or "mic" in p.lower() for snap in ledger.snapshots for p in snap.active_props),
                    "Microphone prop not carried into WorldStateLedger snapshots",
                )

    def test_g6_story_critic_detects_all_five_defects(self) -> None:
        spec = parse_wish(_WEASEL_WISH)
        clean_script = run_story_room(spec)
        clean_shots = plan_directorial_shots(spec, clean_script)
        base_ok = evaluate_story_and_directing(spec, clean_script, clean_shots)
        self.assertTrue(base_ok["passed"], base_ok)

        # (a) Double climax
        two_climax_beats = tuple(replace(b, is_climax=(i in (0, 1))) for i, b in enumerate(clean_script.beats))
        double_climax = replace(
            clean_script,
            beats=two_climax_beats,
            editorial_audit=replace(clean_script.editorial_audit, double_climax_detected=True),
        )
        res_a = evaluate_story_and_directing(spec, double_climax, clean_shots)
        self.assertFalse(res_a["passed"])
        self.assertIn("single_climax_and_causality", res_a["defect_codes"])
        self.assertIn("double_climax", res_a["reflection_delta"])

        # (b) Broken causality (planted_block >= payoff_block)
        bad_links = (
            SetupPayoffLink(
                link_id="sp_bad",
                prop_or_cue="折扇",
                planted_block=2,
                payoff_block=1,
                planted_detail="planted too late",
                payoff_detail="paid off early",
            ),
        )
        bad_causal = replace(clean_script, setup_payoffs=bad_links)
        res_b = evaluate_story_and_directing(spec, bad_causal, clean_shots)
        self.assertFalse(res_b["passed"])
        self.assertIn("single_climax_and_causality", res_b["defect_codes"])
        self.assertTrue(res_b["reflection_delta"])

        # (c) Monotonous identical shot scales on non-POV archetype
        mono_shots = tuple(replace(s, shot_scale="MS") for s in clean_shots)
        if len(mono_shots) < 3:
            self.fail("Expected >= 3 shots for non-POV monotonicity check")
        res_c = evaluate_story_and_directing(spec, clean_script, mono_shots)
        self.assertFalse(res_c["passed"])
        self.assertIn("shot_scale_and_staging_variety", res_c["defect_codes"])
        self.assertIn("shot_scale_and_staging_variety", res_c["reflection_delta"])

        # (d) AI-slop clichés
        slop_turns = tuple(
            replace(dt, surface_text="仿佛命运的安排，他瞬间怔住了。")
            if i == 0
            else dt
            for i, dt in enumerate(clean_script.dialogue_turns)
        )
        slop_script = replace(
            clean_script,
            dialogue_turns=slop_turns,
            editorial_audit=replace(
                clean_script.editorial_audit,
                anti_ai_hits=({"rule": "cliche", "match": "仿佛"},),
            ),
        )
        res_d = evaluate_story_and_directing(spec, slop_script, clean_shots)
        self.assertFalse(res_d["passed"])
        self.assertIn("show_dont_tell_and_anti_slop", res_d["defect_codes"])
        self.assertTrue(res_d["reflection_delta"])

        # (e) Rain / umbrella leak on non-rain wish
        leak_script = replace(clean_script, title="主角撑着雨伞走过雨夜走廊")
        res_e = evaluate_story_and_directing(spec, leak_script, clean_shots)
        self.assertFalse(res_e["passed"])
        self.assertIn("wish_fidelity", res_e["defect_codes"])
        self.assertIn("wish_fidelity", res_e["reflection_delta"])

    def test_autonomous_story_loop_self_heals_via_scripted_writer(self) -> None:
        spec = parse_wish(_WEASEL_WISH)
        fake = _ScriptedDefectThenCleanWriter()
        self.assertIsInstance(fake, StoryWriterProtocol)
        script, shots, report = run_autonomous_story_loop(spec, writer=fake, max_rewrites=3)
        self.assertTrue(report["passed"], report)
        self.assertGreaterEqual(report["rounds_executed"], 2)
        self.assertGreaterEqual(script.rewrite_rounds, 1)
        self.assertLessEqual(report["rounds_executed"], 4)
        self.assertEqual(fake.calls, ["draft", "rewrite"])
        self.assertTrue(fake.rewrite_notes_seen[0].strip())
        self.assertFalse(report["rewrite_trace"][0]["passed"])
        self.assertTrue(report["rewrite_trace"][1]["passed"])
        self.assertEqual(len(shots), len(script.beats))

    def test_world_mem_prop_disappearance_guard(self) -> None:
        base_snap = WorldStateSnapshot(
            block_id="block_01",
            location="studio_desk",
            active_props=("mic",),
            lighting_key="warm_pastel",
            timestamp_s=0.0,
        )
        # Disappearing prop in same location without reason -> fail
        bad = WorldStateLedger(initial_state=base_snap)
        bad.advance_block(
            "block_02",
            reason="continue_talking",
            location="studio_desk",
            active_props=(),
            lighting_key="warm_pastel",
            timestamp_s=4.0,
        )
        rep = bad.validate_continuity()
        self.assertFalse(rep["valid"])
        self.assertIn("unmotivated_prop_vanish", {v["code"] for v in rep["violations"]})

        # Explicit drop_prop: reason -> pass
        dropped = WorldStateLedger(initial_state=base_snap)
        dropped.advance_block(
            "block_02",
            reason="drop_prop: mic placed on desk",
            location="studio_desk",
            active_props=(),
            lighting_key="warm_pastel",
            timestamp_s=4.0,
        )
        self.assertTrue(dropped.validate_continuity()["valid"])

        # Explicit cut_location: reason -> pass
        cut_loc = WorldStateLedger(initial_state=base_snap)
        cut_loc.advance_block(
            "block_02",
            reason="cut_location: rooftop",
            location="rooftop",
            active_props=(),
            lighting_key="warm_pastel",
            timestamp_s=4.0,
        )
        self.assertTrue(cut_loc.validate_continuity()["valid"])

    def test_planned_holds_exempt_tome_and_fail_unplanned_freeze(self) -> None:
        spec = parse_wish(_WEASEL_WISH)
        script = run_story_room(spec)
        shots = plan_directorial_shots(spec, script)
        # Put a deliberate 0.8s title_drop hold at the start of block 0, zero hold on block 1.
        s0 = replace(shots[0], beat_role="title_drop", planned_hold_s=0.8)
        s1 = replace(shots[1], beat_role="setup", planned_hold_s=0.0)
        windows = export_planned_hold_windows((s0, s1), [4.0, 4.0])
        self.assertEqual(windows, [(0.0, 0.8)])

        planned_log = (
            "lavfi.freezedetect.freeze_start: 0.0\n"
            "lavfi.freezedetect.freeze_duration: 0.8\n"
            "lavfi.freezedetect.freeze_end: 0.8\n"
        )
        exempt_res = parse_freezedetect_log(planned_log, max_unplanned_freeze_s=0.5, planned_holds=windows)
        self.assertTrue(exempt_res["passed"], exempt_res)
        self.assertEqual(exempt_res["defect_codes"], [])

        unplanned_log = (
            "lavfi.freezedetect.freeze_start: 5.0\n"
            "lavfi.freezedetect.freeze_duration: 0.8\n"
            "lavfi.freezedetect.freeze_end: 5.8\n"
        )
        fail_res = parse_freezedetect_log(unplanned_log, max_unplanned_freeze_s=0.5, planned_holds=windows)
        self.assertFalse(fail_res["passed"])
        self.assertIn("dead_freeze_motion", fail_res["defect_codes"])

    def test_soft_craft_e2e_file_hygiene(self) -> None:
        win_home_re = re.compile(r"[A-Za-z]:\\Users\\")
        posix_home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
        email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        paths = (
            REPO_ROOT / "koma_h3" / "wish_brain" / "_story_room_runner.py",
            REPO_ROOT / "koma_h3" / "wish_brain" / "_shot_director_planner.py",
            REPO_ROOT / "koma_h3" / "critic" / "story_critic.py",
            Path(__file__).resolve(),
        )
        for path in paths:
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {path.name}")
            self.assertNotIn(b"\r", raw, f"CR in {path.name}")
            text = raw.decode("utf-8")
            self.assertIsNone(win_home_re.search(text), f"Windows home path in {path.name}")
            self.assertIsNone(posix_home_re.search(text), f"POSIX home path in {path.name}")
            self.assertIsNone(email_re.search(text), f"Email in {path.name}")
            tree = ast.parse(text, filename=path.name)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    self.assertFalse(
                        any(a.name.split(".")[0] == "torch" for a in node.names),
                        f"Top-level torch import in {path.name}",
                    )
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(
                        (node.module or "").split(".")[0],
                        "torch",
                        f"Top-level from-torch import in {path.name}",
                    )


if __name__ == "__main__":
    unittest.main()
