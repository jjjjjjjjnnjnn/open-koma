# SPDX-License-Identifier: Apache-2.0
"""Audit 1-4 closure regression shield: fail-closed gates, PaperContract, clean-room prompts, critic/MCP hardening."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest

import numpy as np

from koma_h3.critic.gate_checks import run_g1_checks, run_g3_checks
from koma_h3.critic.gate_runner import evaluate_block_gates, evaluate_sequence_gates
from koma_h3.critic.thresholds import DEFAULT_GATE_THRESHOLDS
from koma_h3.satsuei.border_margin_guard import detect_margin_border
from koma_h3.v3.brain import QDCreativeBrain, lint_shot_graph_playability
from koma_h3.v3.continuity import FrameStateReader, repair_silent_tail_mouth_freeze
from koma_h3.v3.engines.h3_adapter import _strip_internal_scaffolds
from koma_h3.v3.engines.liveportrait_adapter import assert_no_insightface
from koma_h3.v3.funnel import ModeAFunnelRunner, _playability_passed, shot_graph_v3_from_dict
from koma_h3.v3.ir import (CanonicalAssetLock, ShotGraphV3, ShotNodeV3, VisualStateHandover, assert_backend_allowed,
                           lint_clean_visual_prompt, normalize_region)
from koma_h3.v3.mcp_server import MCP_PROTOCOL_VERSION, handle_jsonrpc_request, serve_stdio

WISH = "古天文台日晷悬案"
ALL_SHOTS = ["S01", "S02", "S03", "S04", "S05"]
CLEAN = "Courier lifts the brass lantern rim and tightens knuckles."
SHA = "a" * 64


def _shot(shot_id: str = "S01", **kw: object) -> ShotNodeV3:
    base = {"shot_id": shot_id, "beat_role": "hook", "frame_count": 49,
            "engine_tier": "tier_4_pure_diffusion", "backend_id": "wan22_ti2v_5b", "clean_visual_prompt": CLEAN}
    return ShotNodeV3(**{**base, **kw})


def _graph(*shots: ShotNodeV3, **kw: object) -> ShotGraphV3:
    base = {"graph_id": "G_REG", "title": "Regression Graph", "wish_raw": "regression wish",
            "license_policy": "apache_only", "style_preset_id": "modern_tv_cel", "shots": shots}
    return ShotGraphV3(**{**base, **kw})


def _handover(source: str) -> VisualStateHandover:
    return VisualStateHandover(
        source_shot_id=source, screen_layout_depth="subject held screen-left in the foreground",
        body_support_posture="weight resting on the back foot", eyeline_target="the doorway at frame left",
        prop_state="brass dial resting flat on the ledge",
        residual_env_effect="thin dust drifting through the window light", end_frame_sha256=SHA)


def _repair_clip(moving: bool) -> np.ndarray:
    frames = np.full((12, 48, 64, 3), 70, dtype=np.uint8)
    for i in range(12):
        dy = 2 if (moving and i % 2) else 0
        frames[i, 10 + dy : 38 + dy, 14:50] = (110, 100, 90)
        y0, y1 = (22 + dy, 30 + dy) if moving else (20, 28)
        frames[i, y0:y1, 26:38] = (150, 90, 80) if i % 2 else (80, 60, 50)
    return frames


class TestAuditRegionalAndPaperContract(unittest.TestCase):
    def test_region_gate_fail_closed(self) -> None:
        for region in ("DEU", "Germany", "EL", "EU-27", "XX"):
            with self.subTest(region=region), self.assertRaises(PermissionError):
                assert_backend_allowed("minimax_h3_a2", "regional_community_opt_in", region)
        for bad in ("DE\x00", ["DE"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_region(bad)  # type: ignore[arg-type]
        for ok in ("CN", "JP"):
            cap = assert_backend_allowed("minimax_h3_a2", "regional_community_opt_in", ok)
            self.assertEqual(cap["engine_tier"], "tier_4_pure_diffusion")

    def test_paper_contract_rejects_tampering(self) -> None:
        graph = QDCreativeBrain().plan(WISH, license_policy="apache_only", region="DE", seed=42).graph
        base = graph.to_dict()
        self.assertEqual(shot_graph_v3_from_dict(base).contract_hash, graph.contract_hash)
        cases: list[tuple[str, dict[str, object]]] = []
        for field, value in (
            ("anchor_prompt", "altered anchor"), ("label", "Altered Label"),
            ("storyboard_grid_uri", "asset://tampered"),
        ):
            payload = copy.deepcopy(base)
            payload["asset_vault"][0][field] = value
            cases.append((field, payload))
        for field, value in (("title", "Altered Title"), ("wish_raw", "altered wish raw")):
            payload = copy.deepcopy(base)
            payload[field] = value
            cases.append((field, payload))
        for field, payload in cases:
            with self.subTest(field=field), self.assertRaises(ValueError):
                shot_graph_v3_from_dict(payload)

    def test_clean_visual_prompt_and_h3_scaffold_scrub(self) -> None:
        bad_prompts = (
            ("Z:/tmp/secret", "windows_drive"),
            ("/content/a", "content_root"),
            ("\\\\srv\\share\\f", "unc_path"),
            ("Blocking geometry： centered.", "blocking_geometry"),
            ("subject holds the lantern steady near the door, wind stirs the curtain, "
             "subject holds the lantern steady near the door", "duplicate_clause:"),
        )
        for prompt, needle in bad_prompts:
            with self.subTest(needle=needle):
                issues = lint_clean_visual_prompt(prompt)
                self.assertTrue(any(needle in issue for issue in issues), issues)
                with self.assertRaises(ValueError):
                    _shot(clean_visual_prompt=prompt)
        cleaned = _strip_internal_scaffolds("near refs/a.png end")
        self.assertEqual(cleaned, "near end")
        self.assertNotIn(".png", cleaned)
        self.assertNotIn("refs", cleaned)


class TestAuditShotGraphAndBrain(unittest.TestCase):
    def test_engine_tier_handover_order_and_strict_types(self) -> None:
        with self.assertRaises(ValueError):
            _shot(engine_tier="tier_1_code_only")
        for bad_fc in (True, 23.9):
            with self.subTest(frame_count=bad_fc), self.assertRaises(ValueError):
                _shot(frame_count=bad_fc)
        for label, shots in (
            ("self_ref", (_shot("S01", visual_handover_in=_handover("S01")),)),
            ("forward_ref", (_shot("S01", visual_handover_in=_handover("S02")), _shot("S02"))),
        ):
            with self.subTest(order=label), self.assertRaises(ValueError):
                _graph(*shots)
        with self.assertRaises(ValueError):
            _graph(_shot(), target_canvas=(0, 0))

    def test_qd_brain_no_legacy_prop_and_playability_gate(self) -> None:
        for wish in (WISH, "a dim fog by the pier"):
            blob = json.dumps(
                QDCreativeBrain().plan(wish, license_policy="apache_only", region="DE", seed=42).graph.to_dict(),
                ensure_ascii=False,
            ).lower()
            self.assertNotIn("油灯", blob)
            self.assertNotIn("oil lamp", blob)
        en_blob = json.dumps(
            QDCreativeBrain().plan("dim fog", license_policy="apache_only", region="DE", seed=42).graph.to_dict(),
            ensure_ascii=False,
        )
        self.assertNotIn("信物", en_blob)
        self.assertIn("keepsake", en_blob)
        vault = tuple(
            CanonicalAssetLock(aid, "prop", label, f"weathered {label} with groove", SHA)
            for aid, label in (("prop_a", "dial"), ("prop_b", "key"))
        )
        shots = (_shot("S01", frame_count=49, callback_prop_id="prop_a"), _shot("S02", frame_count=73, callback_prop_id="prop_b"))
        report = lint_shot_graph_playability(_graph(*shots, asset_vault=vault))
        self.assertFalse(report["callback_prop_closed"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["failed_shots"], [])


class TestAuditContinuityAndInsightface(unittest.TestCase):
    def test_assert_no_insightface_hardened(self) -> None:
        for bad in ("buffalo_l", {"insightface"}, b"insightface"):
            with self.subTest(bad=repr(bad)), self.assertRaises(ValueError):
                assert_no_insightface(bad)
        deep: list[object] = []
        cursor = deep
        for _ in range(80):
            child: list[object] = []
            cursor.append(child)
            cursor = child
        with self.assertRaises(ValueError) as ctx:
            assert_no_insightface(deep)
        self.assertIn("depth", str(ctx.exception).lower())
        assert_no_insightface({"detector": "pure_numpy_heuristic"})

    def test_vlm_reader_rejects_nan_script_and_javascript(self) -> None:
        frame = np.full((64, 96, 3), 40, dtype=np.uint8)
        frame[12:52, 20:72] = (220, 200, 180)
        fallback = FrameStateReader().read_end_frame(frame, source_shot_id="S01")
        payloads = (
            '{"screen_layout_depth": NaN}',
            json.dumps({
                "screen_layout_depth": "subject <script>alert(1)</script>",
                "body_support_posture": "javascript:alert(1)",
            }),
        )
        for raw in payloads:
            with self.subTest(raw=raw[:24]):
                reader = FrameStateReader(vlm_reader=lambda _img, _prompt, raw=raw: raw)
                handover = reader.read_end_frame(frame, source_shot_id="S01")
                self.assertEqual(handover.to_dict(), fallback.to_dict())
                text = json.dumps(handover.to_dict(), ensure_ascii=False)
                self.assertNotIn("NaN", text)
                self.assertNotIn("<script", text.lower())
                self.assertNotIn("javascript:", text.lower())

    def test_layer1_repair_roi_boundary_and_edge_weights(self) -> None:
        roi = (20, 14, 44, 34)
        audio = np.zeros(12 * 2000, dtype=np.float32)
        static = _repair_clip(False)
        out, rep = repair_silent_tail_mouth_freeze(static, audio, 48000, mouth_roi=roi, fps=24.0)
        edge = np.zeros((48, 64), dtype=bool)
        edge[14, 20:44] = edge[33, 20:44] = True
        edge[14:34, 20] = edge[14:34, 43] = True
        self.assertTrue(rep["passed_after"])
        self.assertGreater(rep["frames_repaired"], 0)
        self.assertTrue(np.array_equal(out[:, edge], static[:, edge]))
        moving = _repair_clip(True)
        out_m, rep_m = repair_silent_tail_mouth_freeze(moving, audio, 48000, mouth_roi=roi, fps=24.0)
        outside = np.ones((48, 64), dtype=bool)
        outside[14:34, 20:44] = False
        self.assertTrue(rep_m["passed_after"])
        self.assertTrue(np.array_equal(out_m[:, outside], moving[:, outside]))
        self.assertFalse(np.array_equal(out_m[:, ~outside], moving[:, ~outside]))


class TestAuditFunnelAndMcp(unittest.TestCase):
    def test_resume_cache_and_no_policy_escalation(self) -> None:
        self.assertIs(_playability_passed({}), False)
        self.assertIs(_playability_passed({"passed": True}), True)
        with tempfile.TemporaryDirectory() as td:
            runner = ModeAFunnelRunner()
            runner.run(WISH, out_dir=td, apache_only=True, region="DE", pause_after_draft=True, seed=42)
            resumed = runner.resume_hero_from_checkpoint(td)
            hero = resumed["hero_ledger"]
            self.assertEqual(hero["rendered_shots"], [])
            self.assertEqual(sorted(hero["cached_shots"]), ALL_SHOTS)
            self.assertTrue(all(hero["shot_results"][sid]["cache_hit"] for sid in ALL_SHOTS))
            self.assertEqual((resumed["license_policy"], resumed["region"]), ("apache_only", "EU"))
            h3 = QDCreativeBrain().plan(
                WISH, license_policy="regional_community_opt_in", region="CN", seed=42
            ).graph
            with self.assertRaises(PermissionError):
                runner.resume_hero_from_checkpoint(td, patched_graph=h3, apache_only=False, region="CN")
            resumed2 = runner.resume_hero_from_checkpoint(td, apache_only=False, region="CN")
            self.assertEqual(
                (resumed2["license_policy"], resumed2["region"],
                 resumed2["hero_ledger"]["license_policy"], resumed2["hero_ledger"]["region"]),
                ("apache_only", "EU", "apache_only", "EU"),
            )

    def test_mcp_dos_notifications_ids_initialize_and_dry_run_render(self) -> None:
        out = io.StringIO()
        deep = ("[" * 2000 + "NaN" + "]" * 2000, "[" * 4000 + "]" * 4000, "[" * 150 + "]" * 150)
        self.assertEqual(serve_stdio(io.StringIO("\n".join(deep) + "\n"), out), 0)
        codes = [json.loads(line)["error"]["code"] for line in out.getvalue().splitlines()]
        self.assertEqual(codes, [-32700, -32700, -32700])
        # String literals containing many '[' characters must not falsely trip depth guard.
        str_out = io.StringIO()
        benign = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping", "params": {"note": "[[[[[" * 40}})
        self.assertEqual(serve_stdio(io.StringIO(benign + "\n"), str_out), 0)
        self.assertEqual(json.loads(str_out.getvalue())["result"], {})
        self.assertIsNone(handle_jsonrpc_request({"jsonrpc": "2.0", "method": "ping"}))
        notif_out = io.StringIO()
        serve_stdio(io.StringIO(json.dumps({"jsonrpc": "2.0", "method": "ping"}) + "\n"), notif_out)
        self.assertEqual(notif_out.getvalue(), "")
        nan_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": float("nan"), "method": "ping"})
        self.assertEqual((nan_resp["jsonrpc"], nan_resp["id"], nan_resp["error"]["code"]), ("2.0", None, -32600))
        self.assertNotIn("result", nan_resp)
        init = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999-01-01"},
        })
        self.assertEqual(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION)
        self.assertEqual(MCP_PROTOCOL_VERSION, "2024-11-05")
        shot = ShotNodeV3(
            shot_id="S01", beat_role="hook", frame_count=24, engine_tier="tier_1_code_only",
            backend_id="hyperframes_html", clean_visual_prompt=CLEAN,
        )
        response = handle_jsonrpc_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "koma_render_hero", "arguments": {
                "graph": _graph(shot).to_dict(), "dry_run": True, "render_code_pixels": True, "region": "DE",
            }},
        })
        self.assertNotIn("error", response)
        payload = response["result"]["structuredContent"]
        self.assertFalse(payload["render_code_pixels"])
        shot_result = payload["hero_ledger"]["shot_results"]["S01"]
        self.assertEqual(shot_result["status"], "planned")
        self.assertNotIn("telemetry", shot_result)


class TestAuditCriticAndBorder(unittest.TestCase):
    def test_sequence_gate_fail_closed_and_float_flash(self) -> None:
        empty = evaluate_sequence_gates([{"shot_id": "S01"}])
        self.assertNotEqual(empty["overall_status"], "PASS")
        self.assertEqual((empty["overall_status"], empty["overall_pass"]), ("FAIL", False))
        self.assertIn("missing_shot_evidence", empty["defect_codes"])
        frames = np.full((6, 32, 48, 3), 60.0, dtype=np.float32)
        frames[3] = 250.0
        flash = evaluate_sequence_gates([{
            "shot_id": "S01", "frames_thwc": frames, "duration_s": 0.25, "shot_kind": "silent_reaction",
        }])
        self.assertEqual(flash["overall_status"], "FAIL")
        self.assertIn("lighting_pop_discontinuity", flash["defect_codes"])
        self.assertGreater(flash["shots"][0]["lighting_pop_255"], 24.0)

    def test_gate_alias_fallback_malformed_block_and_border_grayscale(self) -> None:
        thr = dict(DEFAULT_GATE_THRESHOLDS)
        d1: list = []
        self.assertTrue(run_g1_checks({"identity_color_drift": None, "color_drift_mae": 99.0}, thr, d1, "blk"))
        self.assertEqual([(d.subcode, d.metric_name) for d in d1], [("identity_color_drift", "identity_color_drift")])
        self.assertGreaterEqual(float(d1[0].observed), 99.0)
        d3: list = []
        self.assertTrue(run_g3_checks({"abs_lag_ms": None, "lip_sync_lag_ms": 500.0}, thr, d3, "blk"))
        self.assertEqual([(d.subcode, d.metric_name) for d in d3], [("lip_sync_lag_exceeded", "abs_lag_ms")])
        bad = np.zeros((2, 8, 8), dtype=np.uint8)
        block = evaluate_block_gates({
            "mouth_roi": [0.2, 0.2, 0.8, 0.8],
            "audio_samples": np.zeros(1024, dtype=np.float32),
            "cross_shot_frames": [bad],
        }, frames_thwc=bad, block_id="malformed")
        self.assertEqual((block["verdict"], block["overall_pass"]), ("FAIL", False))
        subcodes = {d["subcode"] for d in block["defects"]}
        self.assertTrue({"invalid_frame_tensor", "invalid_wave_kl_input"} <= subcodes, subcodes)
        gray = np.full((64, 64, 1), 60, dtype=np.uint8)
        gray[:2] = gray[-2:] = gray[:, :2] = gray[:, -2:] = 240
        border = detect_margin_border(gray)
        self.assertEqual(
            (border["has_border"], border["border_kind"], border["margins_px"]),
            (True, "white", {"top": 2, "bottom": 2, "left": 2, "right": 2}),
        )
        with self.assertRaises(ValueError):
            detect_margin_border(np.zeros((0, 32, 48, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
