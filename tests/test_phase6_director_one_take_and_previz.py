# SPDX-License-Identifier: Apache-2.0
"""Phase 6 tests: painterly_npr_25d, director_one_take, previz_3d_contract, preset, QA CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.v3.design.capsule_recipe import VideoDesignCapsule
from koma_h3.v3.design.director_one_take import (
    DirectorPromptSections,
    MetaphorArcSpec,
    OneTakeAnchorSpec,
    StoryboardGridSpec,
    StyleBakeoffEntry,
    audit_metaphor_emotional_arc,
    audit_one_take_transition_plan,
    build_and_audit_storyboard_grid,
    compile_director_long_take_prompt,
    score_style_bakeoff_matrix,
)
from koma_h3.v3.design.previz_3d_contract import (
    CameraTrackSpec,
    PrevizRenderPassSpec,
    VcuBindingSpec,
    audit_previz_3d_contract,
)
from koma_h3.v3.ir.shot_graph_v3 import STYLE_PRESETS

_IDENT = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-RFC-8259 token: {tok}")


def _run_py(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-X", "utf8", "-B", *args],
        cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True, encoding="utf-8", check=False,
    )


def _clean_arc() -> MetaphorArcSpec:
    return MetaphorArcSpec(
        feeling="quiet isolation turning to warmth",
        object_metaphor="dim train lantern",
        transformation_beat="amber spark returns on cracked glass",
        opening_palette_hex=("#1B2A4A", "#2E4057"),
        closing_palette_hex=("#D97A3E", "#F2C14E"),
        opening_location_id="platform_north",
        ending_location_id="platform_north",
        mirror_callback_present=True,
        shots=(
            {"shot_id": "S01", "role": "setup", "metaphor_link": True, "active_states": ["cracked_lens"]},
            {"shot_id": "S02", "role": "turn", "metaphor_link": True, "active_states": ["cracked_lens"]},
            {"shot_id": "S03", "role": "payoff", "metaphor_link": True, "active_states": []},
        ),
        persistent_states=({"state_id": "cracked_lens", "introduced_at_shot_id": "S01", "resolved_at_shot_id": "S03"},),
    )


def _panels(n: int, *, drop_anchor_at: int = 0) -> tuple[dict[str, object], ...]:
    out = []
    for i in range(1, n + 1):
        anchors = [] if i == drop_anchor_at else ["hero_cream_shirt"]
        out.append({"panel_index": i, "character_anchors": anchors, "beat": f"beat {i}"})
    return tuple(out)


def _clean_previz() -> dict[str, object]:
    return {
        "camera_track": CameraTrackSpec(
            "opencv_rdf", 0.85, 0.85, 0.5, 0.5, 2, (35.0, 35.0), (_IDENT, _IDENT),
            camera_motion="dolly_forward", object_trajectories=({"object_id": "lantern_01", "path": "linear"},),
        ),
        "render_passes": [
            PrevizRenderPassSpec("p_depth", "depth", "previz/depth.exr"),
            PrevizRenderPassSpec("p_diag", "lighting_diagnostic", "previz/lgt.png", lighting_diagnostic_only=True, used_in_final_composite=False),
        ],
        "vcu_binding": VcuBindingSpec(
            missing_fill_rgb=(127, 127, 127), has_src_mask=True, chunk_duration_s=4.5,
            firstclip_anchor_uri="clips/firstclip.mp4", draft_resolution_p=480, target_resolution_p=1080,
            locked_upscale_params=True, upscale_params={"seed": 42},
        ),
    }


class TestPhase6DirectorOneTakeAndPreviz(unittest.TestCase):
    def test_painterly_npr_25d_style_and_preset(self) -> None:
        self.assertIn("painterly_npr_25d", STYLE_PRESETS)
        preset_p = REPO_ROOT / "presets" / "painterly_npr_one_take_v1" / "preset.json"
        raw = preset_p.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
        cap = VideoDesignCapsule.from_dict(data)
        self.assertEqual(cap.capsule_id, "painterly_npr_one_take_v1")
        self.assertEqual(data["style_preset"], "painterly_npr_25d")
        self.assertEqual(data["audio_vacuum_db_range"], [-40, -20])
        self.assertEqual(data["delayed_sub_bass_offset_s"], 0.35)
        self.assertTrue(data["draft_480p_then_locked_1080p"])
        self.assertTrue(data["ban_unmotivated_360_orbit"])
        self.assertEqual(data["default_grid_mode"], "hard_cut_head_trim")
        qa = _run_py(str(REPO_ROOT / "scripts" / "open_koma_qa.py"), "--preset", str(preset_p), "--apache-only", "--json")
        self.assertEqual(qa.returncode, 0, qa.stderr or qa.stdout)
        self.assertTrue(json.loads(qa.stdout, parse_constant=_reject_nonfinite)["passed"])

    def test_metaphor_emotional_arc_and_persistence(self) -> None:
        ok = audit_metaphor_emotional_arc(_clean_arc())
        self.assertTrue(ok["passed"], ok)
        self.assertGreater(ok["warmth_shift"], 0.5)
        self.assertEqual(ok["prune_candidates"], [])

        # Cold-to-cold fails polarity shift; missing mirror fails; vanished state & filler flagged.
        bad = MetaphorArcSpec(
            feeling="isolation", object_metaphor="lantern", transformation_beat="light warms",
            opening_palette_hex=("#102040",), closing_palette_hex=("#102545",),
            opening_location_id="station_a", ending_location_id="station_b", mirror_callback_present=False,
            shots=(
                {"shot_id": "S01", "role": "setup", "metaphor_link": True, "active_states": ["torn_sleeve"]},
                {"shot_id": "S02", "role": "filler", "metaphor_link": False, "active_states": []},
                {"shot_id": "S03", "role": "payoff", "metaphor_link": True, "active_states": ["torn_sleeve"]},
            ),
            persistent_states=({"state_id": "torn_sleeve", "introduced_at_shot_id": "S01"},),
        )
        res = audit_metaphor_emotional_arc(bad)
        self.assertFalse(res["passed"])
        self.assertIn("palette_polarity_shift_missing", res["defects"])
        self.assertIn("mirror_callback_missing", res["defects"])
        self.assertIn("persistent_state_vanished", res["defects"])
        self.assertEqual(res["prune_candidates"], ["S02"])
        self.assertIn("dilutive_shot_prune_candidate", res["warnings"])
        with self.assertRaises(ValueError):
            audit_metaphor_emotional_arc(_clean_arc(), min_warmth_shift=True)  # type: ignore[arg-type]

    def test_storyboard_grid_modes_and_dilution_warning(self) -> None:
        ok = build_and_audit_storyboard_grid(StoryboardGridSpec(
            2, 2, mode="hard_cut_head_trim", panels=_panels(4), expected_character_anchors=("hero_cream_shirt",),
            hard_cut_at_0s=True, trim_head_frames=2, forbid_grid_lines_in_output=True,
        ))
        self.assertTrue(ok["passed"], ok)
        self.assertFalse(ok["resolution_risk"])
        self.assertIn("No visible grid lines", ok["prompt"])

        # >4 panels under 2048px warns unless blocking_preview_only=True.
        warn_3x3 = build_and_audit_storyboard_grid(StoryboardGridSpec(
            3, 3, mode="continuous_ref", panels=_panels(9), expected_character_anchors=("hero_cream_shirt",),
            canvas_long_edge_px=1920,
        ))
        self.assertTrue(warn_3x3["passed"])
        self.assertTrue(warn_3x3["resolution_risk"])
        self.assertIn("grid_resolution_dilution_and_ordering_risk", warn_3x3["warnings"])

        ok_hi = build_and_audit_storyboard_grid(StoryboardGridSpec(
            3, 3, mode="continuous_ref", panels=_panels(9), expected_character_anchors=("hero_cream_shirt",),
            canvas_long_edge_px=2048,
        ))
        self.assertFalse(ok_hi["resolution_risk"])

        bad = build_and_audit_storyboard_grid(StoryboardGridSpec(
            2, 2, mode="hard_cut_head_trim", panels=_panels(4, drop_anchor_at=3),
            expected_character_anchors=("hero_cream_shirt",), hard_cut_at_0s=False, trim_head_frames=0,
            forbid_grid_lines_in_output=False,
        ))
        self.assertFalse(bad["passed"])
        for code in ("grid_head_trim_required", "grid_lines_leak_risk", "grid_character_anchor_drift"):
            self.assertIn(code, bad["defects"])

    def test_one_take_anchors_and_director_prompt(self) -> None:
        ok_t = audit_one_take_transition_plan([OneTakeAnchorSpec("t1", "S01", "S02", True, True, True, "left_to_right")])
        self.assertTrue(ok_t["passed"], ok_t)
        bad_t = audit_one_take_transition_plan([
            OneTakeAnchorSpec("t1", "S01", "S01", True, False, False, "", allow_dissolve=True),
            OneTakeAnchorSpec("t1", "S02", "S03", True, True, True, "right_to_left"),
        ])
        self.assertFalse(bad_t["passed"])
        for code in ("one_take_invalid_transition", "one_take_duplicate_transition_id", "one_take_missing_motion_vector_hint", "one_take_missing_anchor", "jelly_morph_dissolve_disallowed"):
            self.assertIn(code, bad_t["defects"], bad_t["defects"])

        ok_p = compile_director_long_take_prompt(DirectorPromptSections(
            anti_plastic_texture="Rough oil impasto matte surface, zero glossy sheen.",
            camera_trajectory="35mm dolly push forward 1.0 meter along left corridor wall.",
            micro_physics="Coat collar lifts with draft while knuckles flex on railing.",
            tempo_cues="Hold two beats on the shadow edge before turning.",
            script_duration_s=17.0, target_clip_s=15.0, multi_speaker_scene=True,
        ))
        self.assertTrue(ok_p["passed"], ok_p)
        self.assertTrue(ok_p["prompt"].startswith("Rough oil impasto"))
        self.assertIn("No 360-degree orbits.", ok_p["prompt"])
        self.assertIn("Only the speaking character moves their lips.", ok_p["prompt"])
        self.assertAlmostEqual(ok_p["compression_ratio"], 1.1333, places=4)

        # P1 #1: negated 360° does not false-positive; verbatim guardrails are not duplicated.
        neg_p = compile_director_long_take_prompt(DirectorPromptSections(
            "Rough matte gouache.", "35mm dolly push forward 1m. No 360-degree orbits.",
            "Sleeve ripples. Only the speaking character moves their lips.", "Hold 2 beats.",
            15.0, 15.0, multi_speaker_scene=True,
        ))
        self.assertTrue(neg_p["passed"], neg_p)
        self.assertFalse(neg_p["orbit_ban_injected"])
        self.assertFalse(neg_p["lip_isolation_injected"])
        self.assertEqual(neg_p["prompt"].lower().count("no 360-degree orbits."), 1)
        self.assertEqual(neg_p["prompt"].lower().count("only the speaking character moves their lips."), 1)
        avoid_p = compile_director_long_take_prompt(DirectorPromptSections(
            "Matte.", "35mm tracking shot left 2m, avoiding 360° spins.", "Breath mist.", "Beat pause.", 15.0, 15.0,
        ))
        self.assertTrue(avoid_p["passed"], avoid_p)
        cjk_p = compile_director_long_take_prompt(DirectorPromptSections(
            "哑光厚涂。", "35mm 镜头缓慢前推。", "衣袖微动。", "停两拍再转。", 15.0, 15.0, genre_mode="dense_sakuga",
        ))
        self.assertTrue(cjk_p["passed"], cjk_p)
        self.assertGreater(cjk_p["word_count"], 15)

        for bad_cam, code in (
            ("zoom out", "vague_camera_trajectory"),
            ("pan around the room", "vague_camera_trajectory"),
            ("very very slow camera movement", "vague_camera_trajectory"),
            ("Slow 360° orbit around bench", "unmotivated_360_orbit_trap"),
            ("360-degree orbit around the desk", "unmotivated_360_orbit_trap"),
            ("No jitter. 360-degree orbit around desk.", "unmotivated_360_orbit_trap"),
            ("full-360 pan across hall", "unmotivated_360_orbit_trap"),
            ("Camera circles a full circle around the lantern.", "unmotivated_360_orbit_trap"),
        ):
            bp = compile_director_long_take_prompt(DirectorPromptSections(
                "Matte texture.", bad_cam, "Sleeve ripples.", "Beat pause.", 15.0, 15.0,
            ))
            self.assertFalse(bp["passed"], f"{bad_cam}: {bp}")
            self.assertIn(code, bp["defects"], f"{bad_cam}: {bp}")

        # Raw unrounded ratio > 1.25 fails even when round(r, 4) == 1.25.
        raw_over = compile_director_long_take_prompt(DirectorPromptSections(
            "Matte.", "35mm dolly push forward 1m.", "Sleeve ripples.", "Beat pause.", 12.5004, 10.0,
        ))
        self.assertFalse(raw_over["passed"])
        self.assertIn("duration_over_compressed", raw_over["defects"])
        over_c = compile_director_long_take_prompt(DirectorPromptSections(
            "Matte.", "35mm dolly push forward 1 meter.", "Sleeve ripples.", "Beat pause.", 20.0, 10.0,
        ))
        self.assertFalse(over_c["passed"])
        self.assertIn("duration_over_compressed", over_c["defects"])
        with self.assertRaises(ValueError):
            compile_director_long_take_prompt(DirectorPromptSections(
                "Matte.", "35mm dolly forward.", "Sleeve.", "Beat.", float("nan"), 10.0,
            ))
        with self.assertRaises(ValueError):
            compile_director_long_take_prompt(DirectorPromptSections(
                "Matte.", "35mm dolly forward.", "Sleeve.", "Beat.", True, 10.0,  # type: ignore[arg-type]
            ))

    def test_style_bakeoff_matrix(self) -> None:
        rep = score_style_bakeoff_matrix([
            StyleBakeoffEntry("m_alpha", 7.0, 8.0, 8.5, 8.0, 7.5, 7.0),
            StyleBakeoffEntry("m_beta", 9.0, 9.0, 9.2, 8.5, 8.8, 8.0),
        ])
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["winner"], "m_beta")
        self.assertEqual(rep["runner_up"], "m_alpha")
        self.assertGreater(rep["margin"], 0.0)
        mixed = score_style_bakeoff_matrix([
            StyleBakeoffEntry("m_a", 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, prompt_id="p1"),
            StyleBakeoffEntry("m_b", 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, prompt_id="p2"),
        ])
        self.assertFalse(mixed["passed"])
        self.assertIn("bakeoff_mixed_prompt_ids", mixed["defects"])
        with self.assertRaises(ValueError):
            score_style_bakeoff_matrix([StyleBakeoffEntry("m_a", 11.0, 7.0, 7.0, 7.0, 7.0, 7.0)])

    def test_previz_3d_contract_pass_and_fail_closed(self) -> None:
        self.assertTrue(audit_previz_3d_contract(_clean_previz())["passed"])
        non_ortho = ((1.5, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        reflect = ((-1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        bad = audit_previz_3d_contract({
            "camera_track": CameraTrackSpec("opencv_rdf", 0.9, 0.9, 0.5, 0.5, 2, (35.0, 39.0), (non_ortho, reflect)),
            "render_passes": [
                PrevizRenderPassSpec("d1", "lighting_diagnostic", "diag.png", lighting_diagnostic_only=False, used_in_final_composite=True),
            ],
            "vcu_binding": VcuBindingSpec(missing_fill_rgb=(128, 127, 127), has_src_mask=False, chunk_duration_s=6.0, firstclip_anchor_uri="", draft_resolution_p=480, target_resolution_p=1080, locked_upscale_params=False),
        })
        self.assertFalse(bad["passed"])
        for code in (
            "camera_fov_drift", "c2w_not_orthonormal", "c2w_invalid_rotation_det",
            "lighting_diagnostic_missing_guard", "lighting_diagnostic_used_in_final",
            "vcu_missing_fill_not_127_gray", "vcu_missing_src_mask", "vcu_chunk_duration_exceeded",
            "vcu_missing_firstclip_anchor", "vcu_upscale_params_unlocked",
        ):
            self.assertIn(code, bad["defects"], f"missing {code} in {bad['defects']}")
        bad_nan = _clean_previz()
        bad_nan["camera_track"] = CameraTrackSpec("opencv_rdf", float("inf"), 0.9, 0.5, 0.5, 2, (35.0, 35.0), (_IDENT, _IDENT))
        with self.assertRaises(ValueError):
            audit_previz_3d_contract(bad_nan)
        bad_bool = _clean_previz()
        bad_bool["vcu_binding"] = VcuBindingSpec(missing_fill_rgb=(True, 127, 127))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_previz_3d_contract(bad_bool)

    def test_open_koma_qa_director_plan_cli(self) -> None:
        qa_script = str(REPO_ROOT / "scripts" / "open_koma_qa.py")
        plan = {
            "metaphor_arc": _clean_arc().to_dict(),
            "storyboard_grid": StoryboardGridSpec(2, 2, panels=_panels(4), expected_character_anchors=("hero_cream_shirt",)).to_dict(),
            "one_take_transitions": [OneTakeAnchorSpec("t1", "S01", "S02", True, True, True, "left_to_right").to_dict()],
            "director_prompt": DirectorPromptSections("Matte impasto.", "35mm dolly push forward 1m.", "Coat ripples.", "Hold 2 beats.", 16.0, 15.0).to_dict(),
            "style_bakeoff": [StyleBakeoffEntry("wan22_ti2v_5b", 8.0, 8.0, 8.5, 8.0, 8.0, 8.0).to_dict()],
            "previz_3d": {
                "camera_track": _clean_previz()["camera_track"].to_dict(),  # type: ignore[union-attr]
                "render_passes": [p.to_dict() for p in _clean_previz()["render_passes"]],  # type: ignore[union-attr]
                "vcu_binding": _clean_previz()["vcu_binding"].to_dict(),  # type: ignore[union-attr]
            },
        }
        with tempfile.TemporaryDirectory(prefix="koma_dir_qa_") as td:
            p = Path(td) / "director_plan.json"
            p.write_bytes((json.dumps(plan, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            ok = _run_py(qa_script, "--director-plan", str(p), "--json")
            self.assertEqual(ok.returncode, 0, ok.stderr or ok.stdout)
            rep = json.loads(ok.stdout, parse_constant=_reject_nonfinite)
            self.assertTrue(rep["passed"])
            self.assertEqual(len(rep["checks"][0]["sections_run"]), 6)

            empty = Path(td) / "empty.json"
            empty.write_bytes(b"{}\n")
            ef = _run_py(qa_script, "--director-plan", str(empty), "--json")
            self.assertEqual(ef.returncode, 1)

            bad = json.loads(json.dumps(plan, allow_nan=False))
            bad["previz_3d"]["vcu_binding"]["missing_fill_rgb"] = [0, 0, 0]
            bp = Path(td) / "bad.json"
            bp.write_bytes((json.dumps(bad, allow_nan=False) + "\n").encode("utf-8"))
            bf = _run_py(qa_script, "--director-plan", str(bp), "--json")
            self.assertEqual(bf.returncode, 1)
            self.assertIn("director_plan:previz_3d:vcu_missing_fill_not_127_gray", json.loads(bf.stdout)["checks"][0]["errors"])

            # P1 #5: unknown key and explicit null section fail closed with rc=1.
            unk = dict(plan)
            unk["metaphor_arc_typo"] = {}
            up = Path(td) / "unk.json"
            up.write_bytes((json.dumps(unk, allow_nan=False) + "\n").encode("utf-8"))
            uf = _run_py(qa_script, "--director-plan", str(up), "--json")
            self.assertEqual(uf.returncode, 1)
            self.assertIn("director_plan_unknown_key:metaphor_arc_typo", json.loads(uf.stdout)["checks"][0]["errors"])
            nul = {"metaphor_arc": None}
            np_ = Path(td) / "null_sec.json"
            np_.write_bytes((json.dumps(nul, allow_nan=False) + "\n").encode("utf-8"))
            nf = _run_py(qa_script, "--director-plan", str(np_), "--json")
            self.assertEqual(nf.returncode, 1)
            self.assertIn("director_plan_null_section:metaphor_arc", json.loads(nf.stdout)["checks"][0]["errors"])

    def test_review_p1_p2_regressions(self) -> None:
        # P1 #3: persistent state reappearance, invalid order, intro==res, None resolved_at_shot_id.
        reap = audit_metaphor_emotional_arc({
            **_clean_arc().to_dict(),
            "shots": [
                {"shot_id": "S01", "role": "setup", "metaphor_link": True, "active_states": ["scar"]},
                {"shot_id": "S02", "role": "turn", "metaphor_link": True, "active_states": []},
                {"shot_id": "S03", "role": "payoff", "metaphor_link": True, "active_states": ["scar"]},
            ],
            "persistent_states": [{"state_id": "scar", "introduced_at_shot_id": "S01", "resolved_at_shot_id": "S02"}],
        })
        self.assertFalse(reap["passed"])
        self.assertIn("persistent_state_reappeared_after_resolution", reap["defects"])
        inv_ord = audit_metaphor_emotional_arc({
            **_clean_arc().to_dict(),
            "persistent_states": [{"state_id": "cracked_lens", "introduced_at_shot_id": "S03", "resolved_at_shot_id": "S01"}],
        })
        self.assertIn("persistent_state_invalid_order", inv_ord["defects"])
        same_sr = audit_metaphor_emotional_arc({
            **_clean_arc().to_dict(),
            "shots": [
                {"shot_id": "S01", "role": "setup", "metaphor_link": True, "active_states": []},
                {"shot_id": "S02", "role": "turn", "metaphor_link": True, "active_states": []},
                {"shot_id": "S03", "role": "payoff", "metaphor_link": True, "active_states": []},
            ],
            "persistent_states": [{"state_id": "cracked_lens", "introduced_at_shot_id": "S01", "resolved_at_shot_id": "S01"}],
        })
        self.assertIn("persistent_state_vanished", same_sr["defects"])
        none_res = audit_metaphor_emotional_arc({
            **_clean_arc().to_dict(),
            "shots": [
                {"shot_id": "S01", "role": "setup", "metaphor_link": True, "active_states": ["s"]},
                {"shot_id": "S02", "role": "payoff", "metaphor_link": True, "active_states": ["s"]},
            ],
            "persistent_states": [{"state_id": "s", "introduced_at_shot_id": "S01", "resolved_at_shot_id": None}],
        })
        self.assertTrue(none_res["passed"], none_res)

        # Neutral grayscale #0000FF -> #FFFFFF must not pass as cold-to-warm shift.
        gray_shift = audit_metaphor_emotional_arc({
            **_clean_arc().to_dict(), "opening_palette_hex": ["#0000FF"], "closing_palette_hex": ["#FFFFFF"],
        })
        self.assertFalse(gray_shift["passed"])
        self.assertIn("palette_polarity_shift_missing", gray_shift["defects"])

        # P1 #4: strict bool metaphor_link rejects string "false".
        with self.assertRaises(ValueError):
            audit_metaphor_emotional_arc({
                **_clean_arc().to_dict(),
                "shots": [{"shot_id": "S01", "role": "filler", "metaphor_link": "false", "active_states": []}],
                "persistent_states": [],
            })

        # P2 #8: (2, 3) grid allowed; empty beat caught; grid guard omitted when forbid_grid_lines_in_output=False.
        g23 = build_and_audit_storyboard_grid(StoryboardGridSpec(2, 3, panels=_panels(6), expected_character_anchors=("hero_cream_shirt",), canvas_long_edge_px=2048))
        self.assertTrue(g23["passed"], g23)
        g_empty = build_and_audit_storyboard_grid(StoryboardGridSpec(2, 2, panels=({"panel_index": 1, "character_anchors": ["hero_cream_shirt"], "beat": ""}, *_panels(4)[1:]), expected_character_anchors=("hero_cream_shirt",), forbid_grid_lines_in_output=False))
        self.assertIn("grid_panel_beat_empty", g_empty["defects"])
        self.assertNotIn("No visible grid lines", g_empty["prompt"])

        # P2 #6: bakeoff unknown weight rejected, partial weights default omitted to 0.0, raw-float ordering.
        with self.assertRaises(ValueError):
            score_style_bakeoff_matrix([StyleBakeoffEntry("a", 5, 5, 5, 5, 5, 5)], weights={"bogus": 1.0})
        part = score_style_bakeoff_matrix(
            [StyleBakeoffEntry("z_high_tex", 1, 1, 9, 1, 1, 1), StyleBakeoffEntry("a_high_persp", 10, 1, 2, 1, 1, 1)],
            weights={"texture_authenticity": 1.0},
        )
        self.assertEqual(part["winner"], "z_high_tex")
        raw_tie = score_style_bakeoff_matrix(
            [StyleBakeoffEntry("a_lo", 5.00001, 5, 5, 5, 5, 5), StyleBakeoffEntry("z_hi", 5.00004, 5, 5, 5, 5, 5)],
            weights={"perspective_boldness": 1.0},
        )
        self.assertEqual(raw_tie["winner"], "z_hi")

        # P2 #7: empty upscale_params fails, NaN in upscale_params/object_trajectories raises, non-finite c2w emits defect.
        no_up = _clean_previz()
        no_up["vcu_binding"] = VcuBindingSpec(firstclip_anchor_uri="c.mp4", draft_resolution_p=480, target_resolution_p=1080, locked_upscale_params=True, upscale_params={})
        self.assertIn("vcu_upscale_params_unlocked", audit_previz_3d_contract(no_up)["defects"])
        nan_up = _clean_previz()
        nan_up["vcu_binding"] = VcuBindingSpec(firstclip_anchor_uri="c.mp4", upscale_params={"denoise": float("nan")})
        with self.assertRaises(ValueError):
            audit_previz_3d_contract(nan_up)
        nan_obj = _clean_previz()
        nan_obj["camera_track"] = CameraTrackSpec("opencv_rdf", 0.85, 0.85, 0.5, 0.5, 2, (35.0, 35.0), (_IDENT, _IDENT), object_trajectories=({"object_id": "o1", "x": float("inf")},))
        with self.assertRaises(ValueError):
            audit_previz_3d_contract(nan_obj)
        bad_c2w = _clean_previz()
        nan_mat = ((float("nan"), 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        bad_c2w["camera_track"] = CameraTrackSpec("opencv_rdf", 0.85, 0.85, 0.5, 0.5, 2, (35.0, 35.0), (nan_mat, _IDENT))
        self.assertIn("c2w_invalid_shape_or_nonfinite", audit_previz_3d_contract(bad_c2w)["defects"])

    def test_zero_heavy_top_level_imports(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.v3.design.director_one_take; "
            "import koma_h3.v3.design.previz_3d_contract; "
            "import benchmarks.koma_bench.v061_fixtures; "
            "banned = ('numpy', 'scipy', 'torch', 'cv2', 'PIL', 'onnxruntime'); "
            "bad = [m for m in banned if m in sys.modules]; "
            "assert not bad, bad"
        )
        proc = _run_py("-c", code)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
