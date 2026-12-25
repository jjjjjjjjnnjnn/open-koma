# SPDX-License-Identifier: Apache-2.0
"""Phase 1 tests: OTIO ShotGraph IR, TemporalGrid, beat tracker, wish-brain & ND-01/ND-02."""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.contracts_types import DefectTrace, TemporalGrid, WorldMemoryProtocol
from koma_h3.ir import (
    AssetRef,
    CameraOpticsRig,
    Clip,
    Gap,
    RationalTime,
    SetupPayoffEdge,
    ShotGraph,
    TimeRange,
    Track,
    Transition,
    compile_shot_graph_from_director_ir,
    shot_graph_json_schema,
    validate_shot_graph,
)
from koma_h3.timing import temporal_grid as chain_bridge
from koma_h3.runtime.h3 import h3_prompt
from koma_h3.timing import (
    align_h3_frames as timing_align_h3_frames,
    align_ltx_frames,
    align_wan_frames,
    snap_frames_to_grid,
    track_spectral_flux_beats,
)
from koma_h3.wish_brain import (
    CastWorldVault,
    MotionLexicon,
    build_lighting_and_trait_lock_directive,
    compile_director_ir,
    decompose_atomic_subshots,
    enrich_prompt_with_acting_grammar,
    generate_divergent_concepts,
    _intent_parser_core as intent_parser,
    parse_wish,
    plan_directorial_shots,
    run_story_room,
    _shot_director_planner as shot_director,
)
from koma_h3.wish_brain._acting_grammar_ops import build_combat_anti_slop_directive
from koma_h3.memory.world_ledger import WorldStateLedger
from koma_h3.wish_brain._acting_grammar_data import PAINTED_2D_ANTI_CGI_GUARD
from koma_h3.wish_brain._shot_director_plans import _ARCHETYPE_CAMERA_PLANS
from koma_h3.wish_brain._shot_director_types import FLAT_2D_UNSAFE_MOVES


def _make_click_track(bpm: float, duration_s: float = 12.0, sr: int = 24000, offset_s: float = 0.12) -> tuple[np.ndarray, list[float]]:
    n = int(round(duration_s * sr))
    sig = np.zeros(n, dtype=np.float64)
    period_s = 60.0 / bpm
    click_len = int(0.025 * sr)
    ct = np.arange(click_len, dtype=np.float64) / float(sr)
    kick = 0.85 * np.sin(2.0 * math.pi * 110.0 * ct) * np.exp(-ct * 75.0)
    tick = 0.45 * np.sin(2.0 * math.pi * 2400.0 * ct) * np.exp(-ct * 180.0)
    downbeats: list[float] = []
    idx = 0
    while True:
        t0 = offset_s + idx * period_s
        if t0 >= duration_s - 0.05:
            break
        pos = int(round(t0 * sr))
        end = min(n, pos + click_len)
        burst = kick if (idx % 4 == 0) else tick
        sig[pos:end] += burst[: end - pos]
        if idx % 4 == 0:
            downbeats.append(t0)
        idx += 1
    return sig, downbeats


def _assert_all_objects_closed(testcase: unittest.TestCase, node: object, path: str = "$") -> None:
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            testcase.assertIs(node.get("additionalProperties"), False, f"Unclosed schema object at {path}")
        for k, v in node.items():
            _assert_all_objects_closed(testcase, v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _assert_all_objects_closed(testcase, v, f"{path}[{i}]")


class TestPhase1ShotGraphIR(unittest.TestCase):
    def test_closed_schema_three_way_counts_and_validations(self) -> None:
        schema = shot_graph_json_schema()
        _assert_all_objects_closed(self, schema)
        a1 = AssetRef.from_payload("a_hero", "assets/hero.png", b"hero-bytes")
        a2 = AssetRef.from_payload("a_prop", "assets/watch.png", b"prop-bytes")
        rig = CameraOpticsRig(focal_length_mm=35.0, framing="MCU", camera_movement="dolly_in", is_flat_2d_style=True)
        c1 = Clip("c1", "open", TimeRange(RationalTime(0, 24), RationalTime(48, 24)), rig, voice_mode="on_screen", speaker_id="akira", dialogue_text="看这里。", asset_ids=("a_hero", "a_prop"), keyframe_id="kf_1", generation_unit_id="G1")
        g1 = Gap("gap_1", "ma_hold", TimeRange(RationalTime(48, 24), RationalTime(12, 24)), reason="ma_pause")
        tr1 = Transition("tr_1", "cut", "match_cut", RationalTime(0, 24), RationalTime(0, 24))
        c2 = Clip("c2", "react", TimeRange(RationalTime(60, 24), RationalTime(36, 24)), rig, voice_mode="O.S.", speaker_id="akira", asset_ids=("a_hero",), keyframe_id="kf_2", generation_unit_id="G1")
        c3 = Clip("c3", "payoff", TimeRange(RationalTime(96, 24), RationalTime(48, 24)), rig, voice_mode="on_screen", speaker_id="ren", asset_ids=("a_prop",), keyframe_id="kf_2", generation_unit_id="G2")
        edges = (
            SetupPayoffEdge("sp_01", "watch", "c1", "c3", "plant crack", "reveal stop"),
            SetupPayoffEdge("sp_02", "key", "c1", "c2", "sleeve edge", "glance cue"),
        )
        sg = ShotGraph(
            graph_id="sg_test", title="Clock Test", fps=24.0,
            tracks=(Track("v1", "Video1", "Video", (c1, g1, tr1, c2, c3)),),
            assets=(a1, a2), setup_payoffs=edges,
            keyframe_ids=("kf_1", "kf_2"), edit_cut_ids=("c1", "c2", "c3"), generation_unit_ids=("G1", "G2", "G3", "G4"),
            is_flat_2d_style=True,
        )
        self.assertEqual(sg.keyframe_count, 2)
        self.assertEqual(sg.edit_cut_count, 3)
        self.assertEqual(sg.generation_unit_count, 4)
        self.assertEqual(len(sg.setup_payoffs), 2)
        self.assertTrue(validate_shot_graph(sg)["valid"])
        bad = sg.to_dict()
        bad["unexpected_extra"] = 1
        self.assertFalse(validate_shot_graph(bad)["valid"])
        with self.assertRaises(ValueError):
            CameraOpticsRig(camera_movement="dolly_zoom_vertigo", is_flat_2d_style=True)
        with self.assertRaises(ValueError):
            Clip("cx", "bad", TimeRange(RationalTime(0, 24), RationalTime(24, 24)), rig, voice_mode="narrator")


class TestPhase1TemporalGridAndBeatTracker(unittest.TestCase):
    def test_temporal_grid_and_nd02_single_source_snap_up(self) -> None:
        self.assertEqual(timing_align_h3_frames(124), 124)
        self.assertEqual(timing_align_h3_frames(125), 141)
        self.assertEqual(timing_align_h3_frames(13), 22)
        self.assertEqual(align_wan_frames(1), 1)
        self.assertEqual(align_wan_frames(2), 5)
        self.assertEqual(align_wan_frames(17), 17)
        self.assertEqual(align_wan_frames(18), 21)
        self.assertEqual(align_ltx_frames(1), 1)
        self.assertEqual(align_ltx_frames(2), 9)
        self.assertEqual(align_ltx_frames(17), 17)
        self.assertEqual(align_ltx_frames(18), 25)
        self.assertEqual(snap_frames_to_grid(125, offset=5, step=17), 141)
        g_h3 = TemporalGrid("17k+5", 24)
        for n in (1, 5, 6, 13, 22, 120, 124, 125, 192, 240):
            expected = timing_align_h3_frames(n)
            self.assertEqual(intent_parser.align_h3_frames(n), expected, f"intent_parser mismatch at n={n}")
            self.assertEqual(chain_bridge.align_h3_frames(n), expected, f"chain_bridge mismatch at n={n}")
            self.assertEqual(h3_prompt.align_h3_frames(n), expected, f"h3_prompt mismatch at n={n}")
            self.assertEqual(g_h3.align(n), expected, f"TemporalGrid mismatch at n={n}")

    def test_spectral_flux_beat_tracker_120_and_128_bpm(self) -> None:
        for bpm in (120.0, 128.0):
            sig, true_downbeats = _make_click_track(bpm, duration_s=14.0, sr=24000, offset_s=0.14)
            res = track_spectral_flux_beats(sig, 24000, hop_s=0.008)
            self.assertLessEqual(res["hop_s"], 0.01)
            self.assertLess(abs(res["estimated_bpm"] - bpm), 2.0, res)
            detected = res["beats_s"]
            errors_ms = [min(abs(t - d) for d in detected) * 1000.0 for t in true_downbeats]
            med_err_ms = float(np.median(errors_ms))
            self.assertLessEqual(med_err_ms, 20.8, f"BPM={bpm} median error {med_err_ms:.2f}ms > 20.8ms (errors={errors_ms})")
            json.dumps(res, allow_nan=False)


class TestPhase1WishBrainFixesAndHygiene(unittest.TestCase):
    def test_lexicon_pull_back_and_100pct_archetype_slugs(self) -> None:
        lex = MotionLexicon()
        self.assertEqual(len(lex), 168)
        pb = lex.resolve_term("pull-back")
        self.assertIsNotNone(pb)
        self.assertEqual(pb.slug, "pull-back")  # type: ignore[union-attr]
        self.assertEqual(pb.domain, "neural_video")  # type: ignore[union-attr]
        for arch, rows in _ARCHETYPE_CAMERA_PLANS.items():
            for row in rows:
                for slug in row:
                    ent = lex.resolve_term(slug)
                    self.assertIsNotNone(ent, f"Unresolved slug {slug!r} in {arch}")
                    self.assertEqual(ent.domain, "neural_video", f"Non-neural slug {slug!r}")

    def test_flat_2d_ban_listener_os_weighted_subshots_and_combat_tags(self) -> None:
        spec = parse_wish("老钟表匠在木桌边修复怀表，无AI味，30秒")
        script = run_story_room(spec)
        # Explicit and spec-inferred flat-2D style must block dolly-zoom-vertigo / orbit.
        for kw in ({"is_flat_2d_style": True}, {}):
            shots = plan_directorial_shots(spec, script, **kw)
            for s in shots:
                self.assertNotIn(s.camera_move_slug, FLAT_2D_UNSAFE_MOVES)
        self.assertFalse(hasattr(shot_director, "_AUDIO_RHYTHM_MODES"))

        subs = decompose_atomic_subshots(8.0, role="interrupt_hook")
        durs = [round(s.duration_s, 4) for s in subs]
        self.assertGreater(max(durs) - min(durs), 0.05, f"Sub-shot durations should not be uniform: {durs}")
        vault = CastWorldVault(seed_defaults=True)
        anchors = vault.resolve_cast(["akira_demo", "ren_demo"], include_worlds=True)
        locks = build_lighting_and_trait_lock_directive(anchors=anchors)
        self.assertTrue(locks["trait_lock"])
        self.assertEqual(locks["trait_lock"], locks["tear_mole_and_trait_lock"])
        silent_txt = enrich_prompt_with_acting_grammar(subs, focal_length_mm=35, framing="MCU", cadence_note="on-2s", speaker_id="akira_demo", dialogue_zh="你看这里。", emotion="calm", acting_mode="tts", acting_engine="qwen3", lock_directives=locks, transition_out="match_cut")
        for line in silent_txt.splitlines():
            if "role=listener_uke_reaction" in line:
                self.assertNotIn("<d>", line)
                self.assertIn("voice_mode=silent_acting", line)
        os_txt = enrich_prompt_with_acting_grammar(subs, focal_length_mm=35, framing="MCU", cadence_note="on-2s", speaker_id="akira_demo", dialogue_zh="你看这里。", emotion="calm", acting_mode="tts", acting_engine="qwen3", lock_directives=locks, transition_out="match_cut", listener_voice_mode="O.S.")
        for line in os_txt.splitlines():
            if "role=listener_uke_reaction" in line:
                self.assertIn("voice_mode=O.S.", line)
                self.assertIn("[O.S.", line)
        combat = build_combat_anti_slop_directive()
        self.assertIn("黑白闪", combat)
        self.assertIn("Smear", combat)
        self.assertIn("稳", combat)
        self.assertIn("快", combat)

    def test_director_ir_vb07_vb09_and_shot_graph_bridge(self) -> None:
        spec = parse_wish("akira_demo 和 ren_demo 在雨夜站台撑伞对话，日漫无AI味，30秒")
        ledger = WorldStateLedger()
        anchors = ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
        div = generate_divergent_concepts(spec, k=5)
        ir = compile_director_ir(spec, div.winner, cast_anchors=anchors, world_ledger=ledger, offline_story=True)
        self.assertTrue(ir.is_flat_2d_style)
        for blk in ir.blocks:
            tl = blk.act2cut_layers["global_story_layer"]["fields"].get("trait_lock", "")
            self.assertTrue(tl, f"Empty trait_lock in {blk.block_id}")
            self.assertIn(PAINTED_2D_ANTI_CGI_GUARD, blk.prompt_sections.detailed_description)
        self.assertGreaterEqual(len(ledger.transitions), 2)
        self.assertTrue(any(t["field"] == "prop_states" for t in ledger.transitions))
        src_compiler = inspect.getsource(sys.modules["koma_h3.wish_brain._director_ir_compiler"])
        tree_compiler = ast.parse(src_compiler)
        defined_names = {n.name for n in ast.walk(tree_compiler) if isinstance(n, ast.FunctionDef)}
        assigned_names = {t.id for n in ast.walk(tree_compiler) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        called_names = {
            (n.func.id if isinstance(n.func, ast.Name) else n.func.attr)
            for n in ast.walk(tree_compiler)
            if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))
        }
        self.assertNotIn("framing_cycle", assigned_names)
        self.assertNotIn("_infer_momentum_direction", defined_names)
        self.assertNotIn("request_live_scene_craft_payload", called_names)
        sg = compile_shot_graph_from_director_ir(ir)
        self.assertTrue(validate_shot_graph(sg)["valid"])

    def test_defect_trace_protocol_and_style_lora_lazy_pil(self) -> None:
        dt = DefectTrace(
            defect_code="local_visual_defect", gate="G1", subcode="hand_warp", severity="high",
            metric_name="hand_iou", observed=0.31, threshold=0.65, message="hand warp",
            frame_range=(12, 24), bbox_norm=(0.1, 0.2, 0.5, 0.6),
        )
        rt = DefectTrace.from_dict(dt.to_dict())
        self.assertEqual(rt.frame_range, (12, 24))
        self.assertEqual(rt.bbox_norm, (0.1, 0.2, 0.5, 0.6))
        with self.assertRaises(ValueError):
            DefectTrace(defect_code="local_visual_defect", gate="G1", subcode="x", severity="high", metric_name="m", observed=0, threshold=1, message="bad", frame_range=(20, 10))
        self.assertIsInstance(WorldStateLedger(), WorldMemoryProtocol)

        style_path = REPO_ROOT / "koma_h3" / "models" / "_lora_recipe.py"
        tree = ast.parse(style_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "PIL":
                self.fail(f"Top-level PIL import found at line {node.lineno}")
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertNotEqual(a.name.split(".")[0], "PIL")
        probe = f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import koma_h3.models._lora_recipe; assert 'PIL' not in sys.modules; print('NO_PIL')"
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", probe], capture_output=True, text=True, encoding="utf-8", check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("NO_PIL", proc.stdout)

    def test_facade_loc_budgets(self) -> None:
        canonical = [
            ("koma_h3/contracts_types/__init__.py", 250),
            ("koma_h3/timing/temporal_grid.py", 480),
            ("koma_h3/wish_brain/_story_room_runner.py", 480),
            ("koma_h3/wish_brain/_shot_director_planner.py", 480),
            ("koma_h3/wish_brain/_director_ir_compiler.py", 480),
            ("koma_h3/wish_brain/_intent_parser_core.py", 480),
            ("koma_h3/wish_brain/_acting_grammar_ops.py", 480),
            ("koma_h3/wish_brain/_concept_engine.py", 480),
            ("koma_h3/wish_brain/_motion_lexicon_core.py", 480),
        ]
        for rel, cap in canonical:
            loc = len((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(loc, cap, f"{rel} exceeded cap: {loc} > {cap}")


if __name__ == "__main__":
    unittest.main()
