# SPDX-License-Identifier: Apache-2.0
"""Offline unit & integration tests for open-koma 0.5.12.dev0 (Phase 1 + Phase 2A)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from koma_h3.v3.brain import (
    DramaArchitect,
    QDCreativeBrain,
    SubtextDialogueTurn,
    audit_shot_edit_handles,
)
from koma_h3.v3.compiler import HybridShotGraphCompiler
from koma_h3.v3.continuity import (
    CharacterPortraitEntry,
    ExclusiveGpuLeaseSpec,
    PortraitViewRef,
    RefImageSlot,
    audit_outfit_sleeve_bleed,
    audit_shot_ref_binding,
    audit_video_design_bundle,
    build_critic_gbnf_grammar,
    build_critic_json_schema,
    compile_strict_subject_definitions,
    evaluate_gpu_lease,
    evaluate_whole_film_release,
    parse_and_validate_critic_response,
    select_critic_profile,
)
from koma_h3.v3.design import (
    EMOTION_STATES_6,
    BlockingSketchSpec,
    ExpressionSheet2x3Spec,
    PropCardSpec,
    PropConservationLedger,
    PropInventoryEntry,
    ShotAxisAnchorSpec,
    allocate_versioned_asset_id,
    audit_blocking_sketch,
    audit_cel_saturation_and_cleanliness,
    audit_expression_sheet,
    audit_prop_card,
    audit_ref_sheet_anti_halo,
    audit_shot_pair_axis_and_sun_side,
    run_graph_design_preflight,
)
from koma_h3.v3.engines import (
    FIRST_BLOCK_CACHE_NODE_CLASS,
    H3_REF_IMAGE_NODE_CLASS,
    H3_REF_IMAGE_SHORT_EDGE,
    LITECA_NODE_CLASS,
    REFMOD_APPLY_NODE_CLASS,
    REFMOD_EXTRACT_NODE_CLASS,
    REFMOD_LOAD_NODE_CLASS,
    WAN22_NVFP4_LOADER_NODE_CLASS,
    assert_accel_backend_allowed,
    compile_h3_shot_request,
    patch_workflow_accel_nodes,
)
from koma_h3.v3.funnel import (
    ModeAFunnelRunner,
    audit_mono_phone_compat,
    rehearse_shot_graph_pacing,
    shot_graph_v3_from_dict,
)
from koma_h3.v3.ir import ShotGraphV3, ShotNodeV3
from koma_h3.v3.mcp_receipt import build_retry_scene_contract
from koma_h3.v3.mcp_server import handle_jsonrpc_request
from koma_h3.v3.nle_jianying import build_jianying_draft_spec
from koma_h3.v3.profiles import resolve_runtime_profile
from koma_h3.v3.satsuei import (
    apply_cel_speckle_scrub,
    apply_directional_irotresu_and_para,
    apply_low_strength_color_match,
    apply_saturation_ceiling,
    audit_ycbcr_color_burn,
    build_ffmpeg_concat_command,
    build_ffmpeg_concat_manifest,
    build_ffmpeg_trim_command,
    build_halo_free_sharpen_filter,
    compose_bg_rife_char_hold,
    compute_movie_timescale,
    execute_ffmpeg_trim_or_concat,
    trim_and_concat_plan,
    trim_frames_numpy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_SHA = "a" * 64


def _strict(obj: object) -> None:
    json.dumps(obj, ensure_ascii=False, allow_nan=False)


def _call_mcp(req_id: int, name: str, arguments: dict) -> dict:
    resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}})
    assert "error" not in resp, resp
    return resp["result"]["structuredContent"]


class TestZeroHeavyImportsAndPixelCommon(unittest.TestCase):
    def test_clean_subprocess_zero_heavy_imports_incl_numpy(self) -> None:
        probe = (
            "import sys\n"
            "import koma_h3.v3\n"
            "import koma_h3.v3.design._pixel_common\n"
            "import koma_h3.v3.design.asset_sheets\n"
            "import koma_h3.v3.satsuei.clip_trimmer_v3\n"
            "import koma_h3.v3.engines.graph_accel_nodes\n"
            "import koma_h3.v3.continuity.structured_critic_v3\n"
            "heavy = ('numpy', 'torch', 'cv2', 'PIL', 'scipy', 'onnxruntime', 'insightface')\n"
            "leaked = [m for m in heavy if m in sys.modules]\n"
            "assert not leaked, f'heavy leaked: {leaked}'\n"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", probe], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_deduplicated_pixel_helpers_stay_consistent(self) -> None:
        flat = np.full((32, 32, 3), 120, dtype=np.uint8)
        self.assertTrue(audit_cel_saturation_and_cleanliness(flat)["passed"])
        self.assertTrue(audit_ref_sheet_anti_halo(flat)["passed"])
        self.assertTrue(audit_outfit_sleeve_bleed(flat)["passed"])
        out = apply_cel_speckle_scrub(flat)
        out = apply_saturation_ceiling(out)
        out = apply_directional_irotresu_and_para(out)
        self.assertEqual(out.shape, (32, 32, 3))
        self.assertEqual(out.dtype, np.uint8)


class TestAssetSheetsAxisAndPreflight(unittest.TestCase):
    def test_blocking_sketch_fail_closed_and_bw_pixel_guard(self) -> None:
        clean = BlockingSketchSpec("sk_01", "S01", "sketches/s01_bw.png", target_scene_ref_uri="scenes/s01_color.png", has_boxes=True, has_arrows=True)
        gray = np.full((16, 16, 3), 128, dtype=np.uint8)
        self.assertTrue(audit_blocking_sketch(clean, sketch_frame_rgb=gray)["passed"])

        shared = BlockingSketchSpec("sk_02", "S01", "scenes/s01_color.png", target_scene_ref_uri="scenes/s01_color.png", has_annotations=True)
        r_shared = audit_blocking_sketch(shared)
        self.assertFalse(r_shared["passed"])
        self.assertIn("blocking_sketch_overlay_touches_color_scene_ref", r_shared["defects"])

        colored = np.full((16, 16, 3), (255, 20, 20), dtype=np.uint8)
        r_col = audit_blocking_sketch(clean, sketch_frame_rgb=colored)
        self.assertFalse(r_col["passed"])
        self.assertIn("blocking_sketch_pixel_saturation_detected", r_col["defects"])

        r_touch = audit_blocking_sketch(BlockingSketchSpec("sk_03", "S01", "sketches/s03.png", touches_color_scene_ref=True))
        self.assertFalse(r_touch["passed"])

    def test_expression_sheet_prop_card_and_non_overwrite_ids(self) -> None:
        vid1 = allocate_versioned_asset_id("hero_expr", [])
        vid2 = allocate_versioned_asset_id("hero_expr", [vid1])
        self.assertEqual((vid1, vid2), ("hero_expr_v01", "hero_expr_v02"))
        with self.assertRaises(ValueError):
            allocate_versioned_asset_id("hero_expr", ["hero_expr_v01"], requested_version=1)

        hero = ExpressionSheet2x3Spec("hero_expr", "char_a", "sheets/hero_v01.png", tier="hero", emotions=EMOTION_STATES_6)
        self.assertTrue(audit_expression_sheet(hero)["passed"])
        self.assertFalse(audit_expression_sheet(hero, existing_asset_ids=["hero_expr_v01"])["passed"])
        supp_bad = ExpressionSheet2x3Spec("supp_expr", "char_b", "sheets/supp.png", tier="supporting", layout="2x3")
        self.assertIn("expression_sheet_2x3_reserved_for_hero_tier", audit_expression_sheet(supp_bad)["defects"])

        ledger = PropConservationLedger(entries=(PropInventoryEntry("cocoa_can", "Cocoa Can", initial_count=1),))
        pc_ok = PropCardSpec("card_can", "cocoa_can", "props/cocoa_v01.png", aspect_ratio="16:9", background_tone="neutral_mid_gray")
        self.assertTrue(audit_prop_card(pc_ok, ledger=ledger)["passed"])
        pc_bad = PropCardSpec("card_x", "ghost_prop", "props/ghost.png", aspect_ratio="4:3", background_tone="neon_pink")
        defs = audit_prop_card(pc_bad, ledger=ledger)["defects"]
        self.assertIn("prop_card_requires_16_9_aspect_ratio", defs)
        self.assertIn("prop_card_bg_not_neutral_gray", defs)
        self.assertIn("prop_card_missing_from_conservation_ledger", defs)

    def test_shot_axis_anchor_hflip_recommendation(self) -> None:
        a1 = ShotAxisAnchorSpec("S01", screen_axis_side="left", sun_side="right", eyeline_dir="screen_right")
        a2 = ShotAxisAnchorSpec("S02", screen_axis_side="right", sun_side="left", eyeline_dir="screen_left")
        rep = audit_shot_pair_axis_and_sun_side(a1, a2)
        self.assertFalse(rep["passed"])
        self.assertTrue(rep["hflip_recommended"])
        self.assertEqual(rep["target_hflip_shot_id"], "S02")
        a2_mot = ShotAxisAnchorSpec("S02", screen_axis_side="right", sun_side="left", motivated_axis_cut=True)
        self.assertTrue(audit_shot_pair_axis_and_sun_side(a1, a2_mot)["passed"])


class TestDramaCpsAndHandles(unittest.TestCase):
    def test_cps_default_5_hard_8_and_edit_handles(self) -> None:
        t = SubtextDialogueTurn("T01", "S01", "a", "b", "晚安。", "别走。", "probe")
        self.assertEqual(t.target_cps_max, 5.0)
        with self.assertRaises(ValueError):
            SubtextDialogueTurn("T02", "S01", "a", "b", "晚安。", "别走。", "probe", target_cps_max=8.5)
        bible, rep = DramaArchitect().draft_two_hander("雨夜自动贩卖机热可可")
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["target_cps_max_default"], 5.0)
        self.assertEqual(rep["hard_cps_ceiling"], 8.0)
        self.assertGreaterEqual(len(bible.turns), 4)

        ok_h = audit_shot_edit_handles([{"shot_id": "S01", "frame_count": 124, "trim_head_frames": 24, "trim_tail_frames": 36}], fps=24.0)
        self.assertTrue(ok_h["passed"])
        bad_h = audit_shot_edit_handles([{"shot_id": "S01", "frame_count": 73, "trim_head_frames": 0, "trim_tail_frames": 0}], fps=24.0)
        self.assertFalse(bad_h["passed"])
        self.assertIn("insufficient_shot_edit_handle", bad_h["defects"])


class TestSatsueiAndExecutableTrimmer(unittest.TestCase):
    def test_bg_rife_char_hold_sharpen_color_match_and_ycbcr_burn(self) -> None:
        bg0 = np.full((16, 16, 3), 20, dtype=np.uint8)
        bg1 = np.full((16, 16, 3), 100, dtype=np.uint8)
        chars = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(4)]
        chars[0][6:10, 6:10] = (200, 180, 160)
        chars[1][6:10, 7:11] = (200, 180, 160)
        chars[2][6:10, 8:12] = (200, 180, 160)
        chars[3][6:10, 9:13] = (200, 180, 160)
        out = compose_bg_rife_char_hold([bg0, bg1], chars, char_hold_step=2)
        self.assertEqual(len(out), 4)
        # BG corner moves continuously while char patch at idx=0 and idx=1 is held identically.
        self.assertLess(int(out[0][0, 0, 0]), int(out[1][0, 0, 0]))
        self.assertTrue(np.array_equal(out[0][6:10, 7:11], np.array(chars[0][6:10, 7:11], dtype=np.uint8) * (chars[0][6:10, 7:11].max(axis=-1, keepdims=True) > 4) + out[0][0, 0] * (chars[0][6:10, 7:11].max(axis=-1, keepdims=True) <= 4)))
        self.assertTrue(np.all(out[1][6:10, 6] == np.array([200, 180, 160], dtype=np.uint8)))

        sh = build_halo_free_sharpen_filter()
        self.assertEqual(sh["vf"], "cas=0.55:planes=1,unsharp=3:3:0.45:3:3:0.0")
        self.assertEqual(sh["pix_fmt"], "yuv420p10le")

        close = np.full((16, 16, 3), 100, dtype=np.uint8)
        ref = np.full((16, 16, 3), 105, dtype=np.uint8)
        self.assertFalse(apply_low_strength_color_match(close, ref, strength=0.25)["applied"])
        outlier = np.full((16, 16, 3), 40, dtype=np.uint8)
        matched = apply_low_strength_color_match(outlier, np.full((16, 16, 3), 140, dtype=np.uint8), strength=0.25)
        self.assertTrue(matched["applied"])
        self.assertLessEqual(matched["effective_strength"], 0.30)
        with self.assertRaises(ValueError):
            apply_low_strength_color_match(outlier, ref, strength=0.31)

        self.assertTrue(audit_ycbcr_color_burn(np.full((16, 16, 3), 120, dtype=np.uint8))["passed"])
        burned = np.full((16, 16, 3), (255, 0, 255), dtype=np.uint8)
        self.assertFalse(audit_ycbcr_color_burn(burned)["passed"])

    def test_clip_trimmer_numpy_ffmpeg_and_nle_jianying_trims(self) -> None:
        frames = np.arange(10 * 8 * 8 * 3, dtype=np.uint8).reshape(10, 8, 8, 3)
        orig_copy = frames.copy()
        sliced = trim_frames_numpy(frames, trim_in_frames=2, trim_out_frames=3)
        self.assertEqual(sliced.shape, (5, 8, 8, 3))
        self.assertTrue(np.array_equal(sliced[0], frames[2]))
        self.assertTrue(np.array_equal(frames, orig_copy))
        with self.assertRaises(ValueError):
            trim_frames_numpy(frames, trim_in_frames=6, trim_out_frames=5)

        self.assertEqual(compute_movie_timescale(24, 48000), 48000)
        self.assertEqual(compute_movie_timescale(17, 48000), 816000)
        cmd = build_ffmpeg_trim_command("in.mp4", "out.mp4", trim_in_frames=12, trim_out_frames=10, total_frames=100, fps=24.0)
        self.assertIn("-protocol_whitelist", cmd)
        self.assertEqual(cmd[cmd.index("-protocol_whitelist") + 1], "file,pipe")
        self.assertIn("-bf", cmd)
        self.assertEqual(cmd[cmd.index("-bf") + 1], "0")
        self.assertIn("-movie_timescale", cmd)
        self.assertIn("yuv420p10le", cmd)
        self.assertIn("atrim=", " ".join(cmd))

        manifest = build_ffmpeg_concat_manifest(["clips/c10.mp4", "clips/c2.mp4", "clips/c1.mp4"])
        self.assertEqual(manifest.splitlines(), ["file 'clips/c1.mp4'", "file 'clips/c2.mp4'", "file 'clips/c10.mp4'"])
        with self.assertRaises(ValueError):
            build_ffmpeg_concat_manifest(["https://example.com/a.mp4"])
        cc = build_ffmpeg_concat_command("list.txt", "master.mp4")
        self.assertIn("-c", cc)
        self.assertEqual(cc[cc.index("-c") + 1], "copy")
        self.assertTrue(execute_ffmpeg_trim_or_concat(cc, dry_run=True)["dry_run"])

        calls: list[list[str]] = []
        class _Proc:
            returncode = 0
        res_exec = execute_ffmpeg_trim_or_concat(cc, dry_run=False, runner=lambda argv, **kw: (calls.append(argv), _Proc())[1])
        self.assertTrue(res_exec["executed"] and res_exec["ok"])
        self.assertEqual(len(calls), 1)
        plan = trim_and_concat_plan([{"clip_id": "S01", "input_path": "s01.mp4", "total_frames": 90, "trim_in_frames": 6, "trim_out_frames": 12}])
        _strict(plan)

        spec = build_jianying_draft_spec({"fps": 24, "shots": [{"shot_id": "S01", "frame_count": 72, "trim_in_frames": 12, "trim_out_frames": 12, "dialogue_text": "hello"}]})
        seg = spec["tracks"]["video_track"][0]
        self.assertEqual((seg["trim_in_frames"], seg["trim_out_frames"], seg["source_start_us"]), (12, 12, 500_000))
        self.assertEqual(seg["duration_us"], 2_000_000)


class TestAccelNodesAndH3Adapter(unittest.TestCase):
    def test_graph_accel_nodes_apache_only_fbc_refmod_and_nvfp4(self) -> None:
        wf = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan22.safetensors"}},
            "2": {"class_type": H3_REF_IMAGE_NODE_CLASS, "inputs": {"ref_images": []}},
            "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}},
        }
        res_wan = patch_workflow_accel_nodes(wf, backend_id="wan22_ti2v_5b", steps=12, apache_only=True, liteca_mode="K3", use_nvfp4=True)
        classes = {n["class_type"] for n in res_wan["workflow"].values()}
        self.assertIn(WAN22_NVFP4_LOADER_NODE_CLASS, classes)
        self.assertIn(LITECA_NODE_CLASS, classes)
        self.assertIn(FIRST_BLOCK_CACHE_NODE_CLASS, classes)
        self.assertEqual(res_wan["ref_image_short_edge"], H3_REF_IMAGE_SHORT_EDGE)
        self.assertEqual(res_wan["workflow"]["2"]["inputs"]["ref_image_short_edge"], 768)
        self.assertNotIn(LITECA_NODE_CLASS, {n["class_type"] for n in wf.values()})  # input unmutated

        for blocked in ("minimax_h3_a2", "pi_h3_dwd", "ltx2_pro"):
            with self.subTest(blocked=blocked), self.assertRaises(PermissionError):
                patch_workflow_accel_nodes(wf, backend_id=blocked, steps=12, apache_only=True)

        # FirstBlockCache skipped on steps <= 8 and NEVER on pi_h3_dwd.
        res_low = patch_workflow_accel_nodes(wf, backend_id="wan22_ti2v_5b", steps=8, apache_only=True)
        self.assertIn("skipped_first_block_cache_low_steps", res_low["skipped_patches"])
        res_dwd = patch_workflow_accel_nodes(wf, backend_id="pi_h3_dwd", steps=16, apache_only=False, region="CN")
        self.assertIn("skipped_first_block_cache_pi_h3_dwd", res_dwd["skipped_patches"])

        for mode, cls_name in (("extract", REFMOD_EXTRACT_NODE_CLASS), ("load", REFMOD_LOAD_NODE_CLASS), ("apply", REFMOD_APPLY_NODE_CLASS)):
            rm = patch_workflow_accel_nodes(wf, backend_id="minimax_h3_a2", steps=10, apache_only=False, region="CN", refmod_mode=mode, refmod_uri="refmods/hero.safetensors")
            self.assertIn(cls_name, {n["class_type"] for n in rm["workflow"].values()})

    def test_h3_adapter_audio_exclusion_lock(self) -> None:
        shot = ShotNodeV3("S01", "hook", 56, "tier_4_pure_diffusion", "minimax_h3_a2", "Night alley neon rain vending machine glow, character lowers umbrella.")
        req = compile_h3_shot_request(shot, license_policy="regional_community_opt_in", region="CN", audio_exclusion_lock=True)
        self.assertTrue(req["audio_exclusion_lock"])
        self.assertIn("zero BGM", req["audio_exclusion_directive"])
        self.assertIn("zero BGM", req["compiled_prompt"])


class TestStructuredCriticAndWiring(unittest.TestCase):
    def test_structured_critic_schema_gbnf_tiers_parser_and_lease(self) -> None:
        ids = ["S01", "S02", "S03"]
        schema = build_critic_json_schema(ids)
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["findings"]["items"]["properties"]["shot_id"]["enum"], ids)
        gbnf = build_critic_gbnf_grammar(ids)
        self.assertIn("S01", gbnf)
        self.assertIn("shot-id ::=", gbnf)

        for vram, audio, expected_id in (
            (8.0, False, "Qwen/Qwen3.5-4B"),
            (8.5, True, "google/gemma-4-E4B-it"),
            (16.0, False, "Qwen/Qwen3.5-9B"),
            (22.0, True, "openbmb/MiniCPM-o-4_5"),
        ):
            prof = select_critic_profile(vram, require_audio=audio)
            self.assertEqual(prof["model_id"], expected_id)
            self.assertIs(prof["enable_thinking"], False)
            self.assertEqual(prof["mmproj_dtype"], "f16")

        ok_txt = json.dumps({"overall_pass": True, "findings": [{"shot_id": "S01", "severity": "info", "axis": "lighting", "issue": "minor tint", "fix_hint": "keep"}], "summary": "Clean pass."})
        ok_rep = parse_and_validate_critic_response(ok_txt, ids)
        self.assertTrue(ok_rep["valid"] and ok_rep["overall_pass"])

        s07_txt = json.dumps({"overall_pass": True, "findings": [{"shot_id": "S07", "severity": "warn", "axis": "motion", "issue": "drift", "fix_hint": "trim"}], "summary": "Bad id."})
        s07_rep = parse_and_validate_critic_response(s07_txt, ids)
        self.assertFalse(s07_rep["valid"] or s07_rep["overall_pass"])
        self.assertIn("hallucinated_shot_id", s07_rep["defects"])

        self.assertIn("thinking_tag_leak", parse_and_validate_critic_response("<think>hmm</think>" + ok_txt, ids)["defects"])
        self.assertIn("trailing_loop_or_refusal", parse_and_validate_critic_response(ok_txt + "\nI cannot comply\nI cannot comply", ids)["defects"])

        lease = ExclusiveGpuLeaseSpec("comfyui_wan22", vram_budget_gb=8.0, reserve_vram_gb=2.0)
        self.assertTrue(evaluate_gpu_lease(lease, llm_loaded_vram_gb=4.0, required_vram_gb=5.0)["yield_llm_vram"])
        self.assertEqual(evaluate_gpu_lease(lease, active_engine="other_engine")["device"], "cpu")
        spill = evaluate_gpu_lease(lease, shared_gpu_mem_used_mb=256.0, is_windows=True)
        self.assertFalse(spill["passed"])
        self.assertIn("windows_shared_gpu_memory_spill", spill["defects"])

        # Release audit integration.
        bundle = audit_video_design_bundle(frame_rgb=np.full((16, 16, 3), 120, dtype=np.uint8), critic_raw_text=s07_txt, valid_shot_ids=ids)
        self.assertFalse(bundle["passed"])
        self.assertIn("ycbcr_color_burn", bundle["checks"])
        rel = evaluate_whole_film_release(
            {"S01": {"passed": True}},
            sharpness_report={"passed": True},
            audio_report={"passed": True},
            structured_critic_report=s07_rep,
        )
        self.assertFalse(rel["overall_pass"])
        self.assertIn("structured_critic_v3", rel["failed_gates"])

    def test_ref_binding_roles_portrait_uri_funnel_profiles_and_mcp_takes(self) -> None:
        slots = [
            RefImageSlot(1, "character", "char_a", "refs/char_a.png", "dark bob hair"),
            RefImageSlot(2, "blocking_sketch", "sk_01", "sketches/s01_bw.png", "bw staging sketch", clean_isolated_bg=True),
            RefImageSlot(3, "expression_sheet", "exp_a", "sheets/char_a_2x3.png", "neutral gray 2x3 expression sheet"),
        ]
        self.assertTrue(audit_shot_ref_binding("S01", slots)["passed"])
        self.assertIn("blocking_sketch", "\n".join(compile_strict_subject_definitions(slots)))
        bad_slots = slots + [RefImageSlot(4, "background", "bg_01", "bg/alley.png", "night alley")]
        bad_slots[1] = RefImageSlot(2, "blocking_sketch", "sk_01", "sketches/s01_bw.png", "dirty", clean_isolated_bg=False)
        self.assertIn("blocking_sketch_contaminates_color_scene", audit_shot_ref_binding("S01", bad_slots)["defects"])

        entry = CharacterPortraitEntry(
            "char_a", "Aria", "indigo hair", "cream cardigan",
            (PortraitViewRef("front", "refs/aria_f.png", _SHA),),
            expression_sheet_uri="sheets/aria_2x3_v01.png",
        )
        self.assertEqual(CharacterPortraitEntry.from_dict(entry.to_dict()).expression_sheet_uri, "sheets/aria_2x3_v01.png")

        safe_p = resolve_runtime_profile("sm120_8gb_safe", apache_only=True)
        self.assertEqual(safe_p["swap_mode"], "DynamicSwap Exact")
        self.assertEqual(safe_p["comfyui_args"], ["--reserve-vram", "2", "--disable-pinned-memory"])
        self.assertEqual(safe_p["liteca_dtype"], "bf16")
        self.assertTrue(safe_p["int8_video_vae"] and safe_p["exclusive_gpu_lock"] and safe_p["llm_vram_yield"])
        self.assertEqual(resolve_runtime_profile("l4_22gb_hero")["vram_gb"], 22)

        brain_res = QDCreativeBrain().plan("雨夜便利店热可可悬案", license_policy="apache_only", region="DE", seed=42)
        ledger = HybridShotGraphCompiler().compile(brain_res.graph, apache_only=True, region="DE")
        self.assertTrue(ledger["design_preflight"]["passed"])
        rehearsal = rehearse_shot_graph_pacing(brain_res.graph)
        self.assertEqual(rehearsal["cost_usd"], 0.0)
        self.assertIn("edit_handles", rehearsal)

        t = np.linspace(0.0, 0.2, 4800, endpoint=False)
        tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        self.assertTrue(audit_mono_phone_compat(np.stack([tone, tone], axis=1))["passed"])
        self.assertIn("mono_phone_phase_cancellation", audit_mono_phone_compat(np.stack([tone, -tone], axis=1))["defects"])

        paused = ModeAFunnelRunner().run("雨夜便利店热可可", profile="sm120_8gb_safe", apache_only=True, region="DE", pause_after_draft=True)
        self.assertTrue(paused["design_preflight"]["passed"])
        insp = _call_mcp(1, "koma_inspect_graph", {"graph": paused["graph"], "apache_only": True, "region": "DE"})
        self.assertIn("design_preflight", insp)
        self.assertIn("pacing_rehearsal", insp)

        sel = _call_mcp(2, "koma_select_scene_take", {"shot_id": "S01", "take_id": "take_v02", "available_takes": ["take_v01", "take_v02"]})
        self.assertEqual(sel["selected_take_id"], "take_v02")
        self.assertEqual(sel["preserved_takes"], ["take_v01"])
        ret = _call_mcp(3, "koma_retry_scene", {"shot_id": "S01", "reason": "trim tail"})
        self.assertIs(ret["render"], False)
        self.assertIs(ret["render_executed"], False)
        self.assertEqual(ret["status"], "planned_only")

        # Compiler fail-closed on banned desktop appliance prop.
        bad_shot = ShotNodeV3("S01", "hook", 56, "tier_4_pure_diffusion", "wan22_ti2v_5b", "Wide shot with an electric kettle on the counter.")
        bad_g = ShotGraphV3("g_bad", "Bad", "wish", "apache_only", "modern_tv_cel", (bad_shot,))
        with self.assertRaises(ValueError):
            HybridShotGraphCompiler().compile(bad_g, apache_only=True)
        self.assertFalse(run_graph_design_preflight(bad_g)["passed"])

    def test_wave2_review_regressions_fail_closed_critic_trim_handles_and_contracts(self) -> None:
        ids = ["S01", "S02"]
        # Null finding fields must fail closed (no str(None) coercion).
        null_txt = json.dumps({"overall_pass": True, "findings": [{"shot_id": "S01", "severity": "info", "axis": "motion", "issue": None, "fix_hint": None}], "summary": "Ok"})
        null_rep = parse_and_validate_critic_response(null_txt, ids)
        self.assertFalse(null_rep["valid"] or null_rep["overall_pass"])
        self.assertIn("invalid_finding_field_type", null_rep["defects"])
        # maxLength enforcement on issue (>400), fix_hint (>300), and summary (>400).
        long_issue = json.dumps({"overall_pass": True, "findings": [{"shot_id": "S01", "severity": "warn", "axis": "motion", "issue": "x" * 401, "fix_hint": "trim"}], "summary": "Ok"})
        self.assertIn("field_max_length_exceeded", parse_and_validate_critic_response(long_issue, ids)["defects"])
        long_hint = json.dumps({"overall_pass": True, "findings": [{"shot_id": "S01", "severity": "warn", "axis": "motion", "issue": "ok", "fix_hint": "y" * 301}], "summary": "Ok"})
        self.assertIn("field_max_length_exceeded", parse_and_validate_critic_response(long_hint, ids)["defects"])
        long_sum = json.dumps({"overall_pass": True, "findings": [], "summary": "z" * 401})
        self.assertIn("field_max_length_exceeded", parse_and_validate_critic_response(long_sum, ids)["defects"])
        # Repetition loop inside issue must be rejected.
        loop_issue = json.dumps({"overall_pass": True, "findings": [{"shot_id": "S01", "severity": "warn", "axis": "motion", "issue": "mouth drift loop mouth drift loop mouth drift loop", "fix_hint": "trim"}], "summary": "Ok"})
        self.assertIn("refusal_or_loop_detected", parse_and_validate_critic_response(loop_issue, ids)["defects"])
        # Benign analytical observation mentioning "I cannot see" must PASS.
        benign_txt = json.dumps({"overall_pass": True, "findings": [{"shot_id": "S01", "severity": "info", "axis": "lip_sync", "issue": "I cannot see lips behind mask during turn.", "fix_hint": "Verify occlusion window."}], "summary": "Occluded turn passed."})
        benign_rep = parse_and_validate_critic_response(benign_txt, ids)
        self.assertTrue(benign_rep["valid"] and benign_rep["overall_pass"], benign_rep)
        # Assistant refusal starting with "I cannot evaluate" in summary must be rejected.
        refusal_sum = json.dumps({"overall_pass": True, "findings": [], "summary": "I cannot evaluate this video as an AI."})
        refusal_rep = parse_and_validate_critic_response(refusal_sum, ids)
        self.assertFalse(refusal_rep["valid"] or refusal_rep["overall_pass"])
        self.assertIn("trailing_loop_or_refusal", refusal_rep["defects"])

        # Trimmer guards: float/bool target_out_frame and trim_out_frames without total_frames.
        frames = np.zeros((8, 4, 4, 3), dtype=np.uint8)
        for bad_out in (3.5, True, "4"):
            with self.subTest(target_out_frame=bad_out), self.assertRaises(ValueError):
                trim_frames_numpy(frames, target_out_frame=bad_out)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_ffmpeg_trim_command("in.mp4", "out.mp4", trim_out_frames=12, total_frames=None)

        # nle_jianying trim_head_frames/trim_tail_frames fallback on timeline items + opt-in graph mode.
        tl_spec = build_jianying_draft_spec({"fps": 24, "items": [{"subshot_id": "A1", "frame_count": 72, "trim_head_frames": 6, "trim_tail_frames": 6}]})
        tl_seg = tl_spec["tracks"]["video_track"][0]
        self.assertEqual((tl_seg["trim_in_frames"], tl_seg["trim_out_frames"], tl_seg["duration_us"]), (6, 6, 2_500_000))
        g_spec = build_jianying_draft_spec({"fps": 24, "shots": [{"shot_id": "S1", "frame_count": 72, "trim_head_frames": 6, "trim_tail_frames": 6}]}, apply_head_tail_trim=True)
        self.assertEqual(g_spec["tracks"]["video_track"][0]["duration_us"], 2_500_000)

        # h3_adapter preserves continuity_ambient_bed without appending "zero ambient pad".
        amb_shot = ShotNodeV3("S01", "hook", 56, "tier_4_pure_diffusion", "minimax_h3_a2", "Rainy alley neon sign.", continuity_ambient_bed="Soft steady rain outside glass.")
        amb_req = compile_h3_shot_request(amb_shot, license_policy="regional_community_opt_in", region="CN", audio_exclusion_lock=True)
        self.assertIn("zero BGM", amb_req["audio_exclusion_directive"])
        self.assertNotIn("zero ambient pad", amb_req["audio_exclusion_directive"])
        self.assertEqual(amb_req["overall_soundscape"], "Soft steady rain outside glass.")

        # Direct unit tests for assert_accel_backend_allowed & build_retry_scene_contract.
        self.assertEqual(assert_accel_backend_allowed("wan22_ti2v_5b", apache_only=True), "wan22_ti2v_5b")
        with self.assertRaises(PermissionError):
            assert_accel_backend_allowed("ltx2_pro", apache_only=True)
        with self.assertRaises(PermissionError):
            assert_accel_backend_allowed("minimax_h3_a2", apache_only=False, region="DE")
        rc = build_retry_scene_contract("S03", reason="retime hand", render=False, seed=77, next_take_version=3)
        self.assertEqual((rc["next_take_id"], rc["status"], rc["render_executed"], rc["seed"]), ("S03_take_v03", "planned_only", False, 77))
        with self.assertRaises(ValueError):
            build_retry_scene_contract("S03", next_take_version=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
