# SPDX-License-Identifier: Apache-2.0
"""Phase 2B (0.5.4.dev0) offline tests: playable linter, QD brain, frame reader, surgical repair, Mode A funnel."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from koma_h3.critic.lip_audit import audit_talking_lip_activity
from koma_h3.v3.brain import QDCreativeBrain, lint_playable_text, lint_shot_graph_playability
from koma_h3.v3.compiler import HybridShotGraphCompiler
from koma_h3.v3.continuity import (
    FrameStateReader, LayeredSurgicalRepairer, REPAIR_LAYERS,
    audit_handover_continuity, repair_silent_tail_mouth_freeze,
)
from koma_h3.v3.funnel import ModeAFunnelRunner, shot_graph_v3_from_dict
from koma_h3.v3.ir import ShotGraphV3, ShotNodeV3, lint_motion_process_prompt
from koma_h3.v3.mcp_server import handle_jsonrpc_request

REPO_ROOT = Path(__file__).resolve().parents[1]
WISH_A, WISH_B = "古天文台日晷悬案", "深海观测站故障排查"
OLD_DEMO_PROPS = ("铜铃", "怀表", "提灯", "灯笼", "油灯")
ALL_SHOTS = ["S01", "S02", "S03", "S04", "S05"]

def _reject(token: str) -> object:
    raise ValueError(f"non-RFC8259 constant: {token}")

def _strict(payload: object) -> str:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(text, parse_constant=_reject)
    return text

def _avatar(mouth_open: float = 0.0) -> np.ndarray:
    img = np.full((120, 160, 3), (40, 45, 65), dtype=np.uint8)
    head = np.full((88, 80, 3), (235, 212, 198), dtype=np.uint8)
    head[30:38, 18:32] = head[30:38, 46:60] = (25, 22, 30)
    head[26:29, 16:60], head[44:52, 36:44] = (70, 52, 48), (150, 120, 110)
    if mouth_open > 0.0:
        mh = max(2, int(round(14 * mouth_open)))
        head[64 - mh // 2 : 64 - mh // 2 + mh, 26:53] = (70, 35, 40)
    else:
        head[63:66, 28:51] = (110, 60, 60)
    img[16:104, 40:120] = head
    return img

def _lip_clip() -> tuple[np.ndarray, np.ndarray, int]:
    sr, spf, t_len, t_speech = 48000, 2000, 36, 12
    amps = (0.08, 0.14, 0.20, 0.26, 0.18, 0.24, 0.30, 0.12, 0.16, 0.22, 0.28, 0.10)
    audio = np.zeros(t_len * spf, dtype=np.float32)
    frames = np.empty((t_len, 120, 160, 3), dtype=np.uint8)
    for i in range(t_len):
        if i < t_speech:
            t = np.arange(spf, dtype=np.float32) / sr
            audio[i * spf : (i + 1) * spf] = amps[i] * np.sin(2.0 * np.pi * 220.0 * t)
            mouth = amps[i] / 0.30 * 0.9
        else:
            mouth = 1.0 if (i - 12) % 2 == 0 else 0.0
        frames[i] = _avatar(mouth)
    return frames, audio, sr

def _textured_frames() -> np.ndarray:
    yy, xx = np.mgrid[0:24, 0:40]
    raw = np.stack([(xx * 7 + yy * 3) % 200 + 20, (xx * 5 + yy * 11) % 200 + 20, (xx * 13 + yy * 2) % 200 + 20], axis=-1)
    base = raw.astype(np.uint8)
    return np.stack([base, np.roll(base, 1, axis=1), np.roll(base, 1, axis=0)])

def _frame(side: str) -> np.ndarray:
    frame = np.full((64, 96, 3), 20, dtype=np.uint8)
    x0 = 10 if side == "left" else 60
    frame[15:55, x0 : x0 + 25] = (230, 200, 160)
    return frame

def _mcp_call(name: str, arguments: dict, req_id: int = 1) -> dict:
    req = {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    return handle_jsonrpc_request(req)

class TestZeroHeavyImports(unittest.TestCase):
    def test_subprocess_import_has_no_heavy_dependencies(self) -> None:
        code = (
            "import sys\n"
            "import koma_h3.v3, koma_h3.v3.brain, koma_h3.v3.continuity, koma_h3.v3.funnel, koma_h3.v3.mcp_server, koma_h3.v3.profiles\n"
            "banned = ('torch', 'cv2', 'scipy', 'PIL', 'onnxruntime', 'diffusers', 'transformers', 'insightface', 'numpy')\n"
            "print(','.join(sorted({m.split('.')[0] for m in sys.modules if m.split('.')[0] in banned})))\n"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], cwd=str(REPO_ROOT),
                              capture_output=True, text=True, encoding="utf-8", env=env, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "", f"Heavy modules leaked: {proc.stdout.strip()}")

class TestPlayableLinter(unittest.TestCase):
    def test_bilingual_abstract_blocks_and_concrete_visuals_pass(self) -> None:
        rep_zh = lint_playable_text("她感到悲伤，内心挣扎，突然意识到命运的安排，心中一紧，陷入回忆。")
        codes_zh = {v["code"] for v in rep_zh.violations}
        self.assertFalse(rep_zh.passed or rep_zh.has_concrete_visual_verb)
        self.assertTrue({"abstract_sadness", "abstract_inner_conflict", "abstract_realization", "abstract_destiny", "abstract_memory"} <= codes_zh)
        self.assertTrue(rep_zh.suggestions and all(any(k in s for k in ("可拍", "眼神", "手指", "呼吸", "视线")) for s in rep_zh.suggestions))
        self.assertLess(rep_zh.actionability_score, 0.5)
        _strict(rep_zh.to_dict())
        rep_en = lint_playable_text("She feels sad and is lost in memories while inner turmoil makes her heart skip a beat.")
        self.assertFalse(rep_en.passed)
        self.assertTrue({"abstract_sadness", "abstract_memory", "abstract_inner_conflict"} <= {v["code"] for v in rep_en.violations} and rep_en.suggestions)
        for concrete in ("她抬眼盯住日晷边缘，指节收紧压住底座，呼吸停半拍，灰尘簌簌落下。",
                         "He tilts his head, tightens his grip on the brass dial, and exhales slowly."):
            rep = lint_playable_text(concrete)
            self.assertEqual((rep.passed, rep.has_concrete_visual_verb, rep.violations, rep.actionability_score), (True, True, (), 1.0))
        scaffold = lint_playable_text("cold_open shot, she feels sad")
        self.assertFalse(scaffold.passed)
        self.assertIn("scaffold_cold_open", {v["code"] for v in scaffold.violations})
        self.assertEqual(lint_playable_text("  ").violations[0]["code"], "empty_text")

    def test_lint_shot_graph_playability_reports_callback_and_duration_cv(self) -> None:
        result = QDCreativeBrain().plan(WISH_A, license_policy="apache_only", region="DE", seed=42)
        report = lint_shot_graph_playability(result.graph)
        self.assertEqual((report["passed"], report["callback_prop_closed"], report["failed_shots"], len(report["shot_reports"])), (True, True, [], 5))
        self.assertGreaterEqual(report["duration_cv"], 0.02)
        self.assertGreater(report["mean_actionability_score"], 0.5)
        _strict(report)
        prompt = "她抬眼盯住日晷边缘，指节收紧，呼吸停住。"
        equal = tuple(ShotNodeV3(shot_id=sid, beat_role="hook", frame_count=49, engine_tier="tier_4_pure_diffusion",
                                 backend_id="wan22_ti2v_5b", clean_visual_prompt=prompt) for sid in ("S01", "S02"))
        negative = ShotGraphV3(graph_id="g_neg", title="Neg", wish_raw="neg", license_policy="apache_only",
                               style_preset_id="modern_tv_cel", shots=equal, fps=24.0)
        neg = lint_shot_graph_playability(negative)
        self.assertEqual((neg["passed"], neg["callback_prop_closed"], neg["duration_cv"], neg["failed_shots"]), (False, False, 0.0, []))
        with self.assertRaises(TypeError):
            lint_shot_graph_playability(result.graph.to_dict())  # type: ignore[arg-type]

class TestQDCreativeBrain(unittest.TestCase):
    def test_diverge_orthogonal_and_no_old_demo_prop_leak(self) -> None:
        for wish in (WISH_A, WISH_B):
            with self.subTest(wish=wish):
                brain = QDCreativeBrain()
                proposals = brain.diverge_proposals(wish, count=4, seed=42)
                self.assertEqual((len(proposals), brain._last_writer_mode), (4, "offline_qd"))
                for attr in ("tone_axis", "pacing_axis", "medium_contrast_axis", "twist_axis", "style_preset_id", "callback_prop_label", "title"):
                    self.assertEqual(len({getattr(p, attr) for p in proposals}), 4, attr)
                blob = _strict([p.to_dict() for p in proposals])
                hooks = [lint_playable_text(p.hook_visual) for p in proposals]
                self.assertFalse([old for old in OLD_DEMO_PROPS if old in blob])
                self.assertTrue(all(r.passed for r in hooks) and any(r.has_concrete_visual_verb for r in hooks))
                winner, runners = brain.select_qd_elite(proposals)
                self.assertIn(winner, proposals)
                self.assertEqual(len(runners), 2)
                wkey = (winner.style_preset_id, winner.pacing_axis, winner.twist_axis, winner.callback_prop_label)
                for runner in runners:
                    self.assertNotEqual((runner.style_preset_id, runner.pacing_axis, runner.twist_axis, runner.callback_prop_label), wkey)

    def test_plan_two_genres_apache_and_regional_compile_cleanly(self) -> None:
        for wish in (WISH_A, WISH_B):
            for policy, region, apache in (("apache_only", "DE", True), ("regional_community_opt_in", "CN", False)):
                with self.subTest(wish=wish, policy=policy, region=region):
                    res = QDCreativeBrain().plan(wish, license_policy=policy, region=region, seed=42)
                    self.assertEqual((res.writer_mode, len(res.graph.shots), len(res.elites), len(res.rejected_proposals)), ("offline_qd", 5, 3, 1))
                    self.assertTrue(res.playability_report["passed"])
                    backends = {s.backend_id for s in res.graph.shots}
                    if apache:
                        self.assertFalse(any(b.startswith("minimax_h3_") for b in backends))
                    else:
                        self.assertTrue({"minimax_h3_a2", "minimax_h3_a3"} <= backends)
                    self.assertEqual((res.graph.license_policy, res.graph.region), (policy, region))
                    blob = _strict(res.winner.to_dict())
                    self.assertFalse([old for old in OLD_DEMO_PROPS if old in blob])
                    _strict(res.to_dict())
                    ledger = HybridShotGraphCompiler().compile(res.graph, apache_only=apache, region=region)
                    self.assertEqual((ledger["rendered_shots"], ledger["cached_shots"], ledger["license_policy"]),
                                     (ALL_SHOTS, [], "apache_only" if apache else policy))
                    self.assertTrue(all(not v for v in ledger["prompt_lint"].values()) and all(not c["cache_hit"] for c in ledger["tool_calls"]))
                    _strict(ledger)

    def test_llm_writer_valid_json_and_malformed_fallback(self) -> None:
        proposal = {
            "proposal_id": "llm_sundial_1", "title": "The Sundial Ledger",
            "premise": "The archivist holds the brass dial under the lamp while a second mark waits on its rim.",
            "style_preset_id": "ink_wash_shanhai", "tone_axis": "cold_hushed_dread",
            "pacing_axis": "slow_burn_held_then_snap", "medium_contrast_axis": "vector_emblem_vs_hand_painted_ink",
            "twist_axis": "reversed_observer_out_of_frame", "callback_prop_label": "brass dial",
            "hook_visual": "The archivist pinches the brass dial rim between thumb and forefinger, knuckles pale under the lamp.",
            "escalation_beats": [
                "The archivist tilts the brass dial toward the lamp and taps one knuckle on the worn rim.",
                "A second mark catches the light as the thumb drags along the rim and dust sifts down.",
                "The archivist presses the dial flat on the stone ledge and holds both palms steady.",
            ],
            "dialogue_beats": [
                {"speaker": "archivist", "text": "Keep your thumb off the dial groove and hold your palm under the lamp.", "emotion_tag": "measured"},
                {"speaker": "visitor", "text": "Turn your palm up and tap the rim once more.", "emotion_tag": "measured"},
            ],
        }
        good = QDCreativeBrain(llm_writer=lambda _prompt: _strict({"proposals": [proposal]}))
        proposals = good.diverge_proposals(WISH_A, count=4, seed=42)
        self.assertEqual((good._last_writer_mode, len(proposals), proposals[-1].proposal_id), ("llm_assisted", 5, "llm_sundial_1"))
        planned = good.plan(WISH_A, license_policy="apache_only", region="DE", seed=42)
        self.assertEqual((planned.writer_mode, planned.winner.proposal_id, planned.graph.title, planned.playability_report["passed"]),
                         ("llm_assisted", "llm_sundial_1", "The Sundial Ledger", True))
        _strict(planned.to_dict())
        abstract_payload = {"proposals": [{**proposal, "proposal_id": "llm_bad",
                                          "hook_visual": "She feels sad and is lost in memories under the lamp."}]}
        def _raise(_prompt: str) -> str:
            raise RuntimeError("writer offline")
        for writer in (lambda _p: "not json { <html>", lambda _p: '{"proposals": NaN}',
                       lambda _p: _strict(abstract_payload), _raise):
            with self.subTest(writer=writer):
                brain = QDCreativeBrain(llm_writer=writer)
                diverged = brain.diverge_proposals(WISH_B, count=4, seed=42)
                self.assertEqual(brain._last_writer_mode, "offline_qd")
                self.assertTrue(len(diverged) == 4 and all(p.proposal_id.startswith("qd_42_") for p in diverged))
                fallback = brain.plan(WISH_B, license_policy="apache_only", region="DE", seed=42)
                self.assertEqual(fallback.writer_mode, "offline_qd")
                self.assertTrue(fallback.winner.proposal_id.startswith("qd_42_") and fallback.playability_report["passed"])

class TestFrameStateReaderAndContinuity(unittest.TestCase):
    def test_numpy_fallback_extracts_real_sha256(self) -> None:
        frame = _frame("left")
        reader = FrameStateReader()
        ho = reader.read_end_frame(frame, source_shot_id="S01")
        expected = hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()
        self.assertEqual(ho.end_frame_sha256, expected)
        self.assertEqual(len(expected), 64)
        self.assertIn("screen-left", ho.screen_layout_depth)
        fields = [ho.screen_layout_depth, ho.body_support_posture, ho.eyeline_target, ho.prop_state, ho.residual_env_effect]
        self.assertTrue(all(fields) and len(set(fields)) == 5)
        self.assertEqual(lint_motion_process_prompt(ho.to_prompt_clause()), [])
        _strict(ho.to_dict())
        batch = np.stack([np.zeros_like(frame), frame])
        self.assertEqual(reader.read_end_frame(batch, source_shot_id="S01").end_frame_sha256, expected)

    def test_vlm_reader_valid_malicious_and_fallback(self) -> None:
        frame = _frame("left")
        good = {"screen_layout_depth": "subject held screen-left in the foreground", "body_support_posture": "weight resting on the back foot", "eyeline_target": "the brass dial rim at frame right", "prop_state": "brass dial resting flat on the ledge", "residual_env_effect": "thin dust drifting through the lamp beam"}
        reader = FrameStateReader(vlm_reader=lambda _img, _prompt: _strict(good))
        ho = reader.read_end_frame(frame, source_shot_id="S01")
        self.assertEqual([getattr(ho, k) for k in good], list(good.values()))
        self.assertEqual(reader._last_vlm_error, "")
        self.assertEqual(ho.end_frame_sha256, hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest())
        fallback = FrameStateReader().read_end_frame(frame, source_shot_id="S01")
        malicious = {"screen_layout_depth": "refs/s01_end.png blocking geometry: subject screen-left", "body_support_posture": "cold_open /content/state", "eyeline_target": "Z:/build/state.png", "prop_state": "color palette: warm red", "residual_env_effect": "motivate shot 2"}
        bad_reader = FrameStateReader(vlm_reader=lambda _img, _prompt: _strict(malicious))
        ho_bad = bad_reader.read_end_frame(frame, source_shot_id="S01")
        self.assertEqual(ho_bad.to_dict(), fallback.to_dict())
        blob = _strict(ho_bad.to_dict()).lower()
        self.assertFalse([t for t in ("refs/", ".png", "blocking geometry", "cold_open", "color palette", "motivate", "/content/") if t in blob])
        self.assertEqual(lint_motion_process_prompt(ho_bad.to_prompt_clause()), [])
        mixed = FrameStateReader(vlm_reader=lambda _i, _p: {**malicious, "screen_layout_depth": good["screen_layout_depth"]})
        ho_mixed = mixed.read_end_frame(frame, source_shot_id="S01")
        self.assertEqual((ho_mixed.screen_layout_depth, ho_mixed.prop_state), (good["screen_layout_depth"], fallback.prop_state))
        invalid_reader = FrameStateReader(vlm_reader=lambda _i, _p: "not-json at all")
        self.assertEqual(invalid_reader.read_end_frame(frame, source_shot_id="S01").to_dict(), fallback.to_dict())
        self.assertEqual(invalid_reader._last_vlm_error, "invalid_payload")
        def _boom(_img: object, _prompt: str) -> str:
            raise RuntimeError("vlm offline")
        error_reader = FrameStateReader(vlm_reader=_boom)
        self.assertEqual(error_reader.read_end_frame(frame, source_shot_id="S01").to_dict(), fallback.to_dict())
        self.assertIn("RuntimeError", error_reader._last_vlm_error)

    def test_audit_handover_continuity_passes_and_flags_axis_flip(self) -> None:
        reader = FrameStateReader()
        prev = reader.read_end_frame(_frame("left"), source_shot_id="S01")
        same = reader.audit_handover_continuity(prev, _frame("left"), next_shot_id="S02")
        self.assertEqual((same["passed"], same["axis_flip_suspected"], same["prev_side"], same["next_side"], same["warnings"]), (True, False, "screen-left", "screen-left", []))
        _strict(same)
        flipped = audit_handover_continuity(prev, _frame("right"), next_shot_id="S02")
        self.assertEqual((flipped["passed"], flipped["axis_flip_suspected"], flipped["next_side"]), (False, True, "screen-right"))
        self.assertIn("axis_flip_suspected", flipped["warnings"])
        _strict(flipped)

class TestLayeredSurgicalRepair(unittest.TestCase):
    def test_repair_silent_tail_mouth_freeze_keeps_audible_frames_and_outside_roi(self) -> None:
        frames, audio, sr = _lip_clip()
        roi = (66, 72, 94, 88)
        before = audit_talking_lip_activity(frames, audio, sr, mouth_roi=roi, fps=24.0)
        self.assertGreater(before["silent_mouth_twitch_score"], 0.5)
        fixed, report = repair_silent_tail_mouth_freeze(frames, audio, sr, mouth_roi=roi, fps=24.0)
        self.assertGreater(report["before_silent_twitch"], 0.5)
        self.assertLessEqual(report["after_silent_twitch"], 0.05)
        self.assertEqual((report["passed_after"], report["mouth_roi"]), (True, [66, 72, 94, 88]))
        self.assertGreater(report["frames_repaired"], 0)
        _strict(report)
        self.assertEqual((fixed.dtype, fixed.shape), (np.uint8, frames.shape))
        self.assertTrue(np.array_equal(fixed[:12], frames[:12]))
        outside = np.ones((120, 160), dtype=bool)
        outside[72:88, 66:94] = False
        self.assertTrue(np.array_equal(fixed[:, outside], frames[:, outside]))
        after = audit_talking_lip_activity(fixed, audio, sr, mouth_roi=roi, fps=24.0)
        self.assertLessEqual(after["silent_mouth_twitch_score"], 0.05)
        self.assertNotIn("silent_mouth_twitch", after["defect_codes"])

    def test_four_layer_routes_and_bounded_repair_budget(self) -> None:
        self.assertEqual(REPAIR_LAYERS, ("layer_1_pixel_micro_surgery", "layer_2_post_compositor_rebalance",
                                         "layer_3_single_shot_audio_or_seed", "layer_4_engine_reroute"))
        routes = {
            "silent_mouth_twitch": (1, "repair_silent_tail_mouth_freeze", False),
            "white_border_blowout": (2, "trim_margin_border_safe", False),
            "audio_true_peak_exceeded": (2, "apply_true_peak_limiter", False),
            "frozen_mouth_during_speech": (3, "rebind_voxcpm2_audio_guide", True),
            "dead_freeze_motion": (4, "reroute_fl2va_motion_lora", True),
        }
        repairer = LayeredSurgicalRepairer()
        for code, (idx, action, rerender) in routes.items():
            plan = repairer.plan_repair(code, shot_id="S01")
            self.assertEqual((plan["layer_index"], plan["layer"], plan["action"], plan["requires_diffusion_rerender"]),
                             (idx, REPAIR_LAYERS[idx - 1], action, rerender))
            _strict(plan)
        with self.assertRaises(ValueError):
            repairer.plan_repair("no_such_defect", shot_id="S01")
        for bad in ({"max_global_repairs": -1}, {"max_per_shot_repairs": True}, {"max_global_repairs": 1.5}):
            with self.assertRaises(ValueError):
                LayeredSurgicalRepairer(**bad)  # type: ignore[arg-type]
        tiny = _textured_frames()
        per_shot = LayeredSurgicalRepairer(max_global_repairs=3, max_per_shot_repairs=1)
        _, ledger = per_shot.execute_pixel_repairs("S01", tiny, ["white_border_blowout", "black_margin_border"])
        self.assertEqual((ledger["repairs_applied"], len(ledger["skipped_repairs"]), ledger["skipped_repairs"][0]["reason"]), (1, 1, "repair_budget_exhausted"))
        self.assertEqual((ledger["passed_after"], ledger["budget"]["global_used"], ledger["budget"]["shot_used"], ledger["budget"]["shot_remaining"]), (False, 1, 1, 0))
        _strict(ledger)
        frames, audio, sr = _lip_clip()
        global_cap = LayeredSurgicalRepairer(max_global_repairs=1, max_per_shot_repairs=2)
        fixed, first = global_cap.execute_pixel_repairs("S01", frames, ["silent_mouth_twitch"], audio_samples=audio, sr=sr, mouth_roi=(66, 72, 94, 88))
        self.assertEqual((first["repairs_applied"], first["passed_after"], fixed.shape), (1, True, frames.shape))
        _, second = global_cap.execute_pixel_repairs("S02", tiny, ["white_border_blowout"])
        self.assertEqual((second["repairs_applied"], second["executed_repairs"], second["skipped_repairs"][0]["reason"],
                          second["budget"]["global_remaining"], second["passed_after"]),
                         (0, [], "repair_budget_exhausted", 0, False))
        no_pixel = LayeredSurgicalRepairer()
        _, deferred = no_pixel.execute_pixel_repairs("S01", tiny, ["frozen_mouth_during_speech"])
        self.assertEqual((deferred["repairs_applied"], len(deferred["deferred_repairs"]), deferred["budget"]["global_used"], deferred["passed_after"]),
                         (0, 1, 0, False))

class TestModeAFunnelRunner(unittest.TestCase):
    def test_default_mode_completes_draft_and_hero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = ModeAFunnelRunner().run(WISH_A, out_dir=td, profile="local-8gb", apache_only=True, region="DE", dry_run=True, seed=42)
            self.assertEqual((res["status"], res["hero_executed"], res["dry_run"], res["profile"]),
                             ("completed_draft_and_hero", True, True, "local-8gb"))
            self.assertEqual((res["runtime_profile"]["license_policy"], res["runtime_profile"]["h3_permitted"]), ("apache_only", False))
            self.assertTrue(res["playability_passed"])
            self.assertEqual((res["hero_ledger"]["rendered_shots"], res["hero_ledger"]["cached_shots"]), (ALL_SHOTS, []))
            self.assertFalse(any(s["backend_id"].startswith("minimax_h3_") for s in res["graph"]["shots"]))
            _strict(res)
            out = Path(td)
            for name in ("draft_graph_v3.json", "draft_ledger.json", "hero_ledger.json", "funnel_report.json"):
                raw = (out / name).read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw, name)
                json.loads(raw.decode("utf-8"), parse_constant=_reject)
            summary = json.loads((out / "funnel_report.json").read_text(encoding="utf-8"))
            self.assertEqual((summary["hero_rendered_shots"], summary["status"]), (ALL_SHOTS, "completed_draft_and_hero"))
            with self.assertRaises(FileNotFoundError):
                ModeAFunnelRunner().resume_hero_from_checkpoint(out / "missing_ckpt")

    def test_pause_after_draft_and_patched_resume_uses_paper_contract_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runner = ModeAFunnelRunner()
            paused = runner.run(WISH_A, out_dir=td, profile="local-8gb", apache_only=True, region="DE",
                                pause_after_draft=True, dry_run=True, seed=42)
            self.assertEqual((paused["status"], paused["hero_executed"], paused["checkpoint_dir"]),
                             ("paused_after_draft", False, str(Path(td))))
            out = Path(td)
            names = {p.name for p in out.iterdir()}
            self.assertTrue({"draft_graph_v3.json", "draft_ledger.json", "checkpoint_meta.json"} <= names)
            self.assertNotIn("hero_ledger.json", names)
            patched_resp = _mcp_call("koma_patch_shot", {
                "graph": paused["graph"], "shot_id": "S03", "patch": {"dialogue_text": "Put the dial down and hold still."},
            })
            patched_payload = patched_resp["result"]["structuredContent"]
            self.assertEqual((patched_payload["changed_shots"], patched_payload["rerender_required"]), (["S03"], True))
            patched = shot_graph_v3_from_dict(patched_payload["patched_graph"])
            self.assertEqual(patched.contract_hash, patched_payload["contract_hash"])
            resumed = runner.resume_hero_from_checkpoint(td, patched_graph=patched)
            self.assertEqual((resumed["status"], resumed["resumed_from_draft"], resumed["hero_executed"]),
                             ("completed_draft_and_hero", True, True))
            hero = resumed["hero_ledger"]
            self.assertEqual((hero["rendered_shots"], hero["diff"]["changed"]), (["S03"], ["S03"]))
            self.assertEqual(sorted(hero["cached_shots"]), ["S01", "S02", "S04", "S05"])
            self.assertEqual(sorted(hero["diff"]["unchanged"]), ["S01", "S02", "S04", "S05"])
            draft_results = paused["draft_ledger"]["shot_results"]
            for sid in ("S01", "S02", "S04", "S05"):
                self.assertTrue(hero["shot_results"][sid]["cache_hit"], sid)
                self.assertEqual(hero["shot_results"][sid]["content_hash"], draft_results[sid]["content_hash"])
            self.assertFalse(hero["shot_results"]["S03"]["cache_hit"])
            cached_calls = [c for c in hero["tool_calls"] if c["tool"] == "paper_contract_cache"]
            self.assertEqual(len(cached_calls), 4)
            self.assertTrue(all(c["cache_hit"] for c in cached_calls))
            self.assertEqual(len([c for c in hero["tool_calls"] if not c["cache_hit"]]), 1)
            _strict(resumed)
            self.assertTrue({"hero_ledger.json", "funnel_report.json"} <= {p.name for p in out.iterdir()})
            summary = json.loads((out / "funnel_report.json").read_text(encoding="utf-8"))
            self.assertEqual((summary["hero_rendered_shots"], sorted(summary["hero_cached_shots"])),
                             (["S03"], ["S01", "S02", "S04", "S05"]))

if __name__ == "__main__":
    unittest.main()
