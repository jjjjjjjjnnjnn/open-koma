"""Phase 1 tests: HyperFrames code engine, MIT liveportrait_silent & HybridShotGraphCompiler."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.v3.compiler import HybridShotGraphCompiler
from koma_h3.v3.engines import (
    assert_no_insightface,
    build_code_scene_manifest,
    build_hyperframes_html,
    render_code_scene_frames,
    render_liveportrait_silent_clip,
)
from koma_h3.v3.ir import (
    CanonicalAssetLock,
    DependencyEdgeV3,
    ShotGraphV3,
    ShotNodeV3,
)

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_BANNED_TOP = {"torch", "cv2", "scipy", "PIL", "onnxruntime", "diffusers", "transformers"}
_V3_FILES = (
    ("koma_h3/v3/engines/__init__.py", 100),
    ("koma_h3/v3/engines/code_hyperframes.py", 380),
    ("koma_h3/v3/engines/liveportrait_adapter.py", 280),
    ("koma_h3/v3/compiler.py", 420),
)


def _asset(aid: str = "lead_1", kind: str = "character", sha: str = _SHA_A) -> CanonicalAssetLock:
    return CanonicalAssetLock(aid, kind, aid, "hand-brushed sumi ink warrior silhouette", sha)


class TestP1HybridEnginesAndCompiler(unittest.TestCase):
    def test_module_hygiene_loc_and_zero_top_level_heavy_imports(self) -> None:
        for rel, cap in _V3_FILES:
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), rel)
            text = raw.decode("utf-8")
            self.assertLessEqual(len(text.splitlines()), cap, f"{rel} exceeded {cap} LOC")
            tree = ast.parse(text, filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], _BANNED_TOP, f"{rel}: {a.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], _BANNED_TOP, f"{rel}: {node.module}")

    def test_hyperframes_native_4k_zero_vram_render_and_html(self) -> None:
        spec = {"scene_kind": "title_hook_card", "title": "MOUNTAIN ECHO", "subtitle": "Ink Wash Opening"}
        html_doc = build_hyperframes_html(spec, width=3840, height=2160, duration_s=2.0)
        self.assertIn("window.renderAt=function(timeMs)", html_doc)
        self.assertNotIn("https://", html_doc)
        self.assertNotIn("http://", html_doc)

        man = build_code_scene_manifest(spec, width=3840, height=2160, frame_count=2)
        self.assertEqual(man["vram_est_mib"], 0)
        self.assertTrue(man["native_4k"])
        json.dumps(man, ensure_ascii=False, allow_nan=False)

        frames, tel = render_code_scene_frames(spec, width=3840, height=2160, frame_count=2, use_browser=False)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].shape, (2160, 3840, 3))
        self.assertEqual(frames[0].dtype, np.uint8)
        self.assertEqual(tel["vram_mib"], 0)
        self.assertTrue(tel["upscale_bypassed"])
        self.assertTrue(tel["native_4k"])
        json.dumps(tel, ensure_ascii=False, allow_nan=False)

    def test_liveportrait_anti_insightface_guard_and_silent_clip(self) -> None:
        bad_token = "insight" + "face"
        with self.assertRaises(ValueError):
            assert_no_insightface({"detector": bad_token})
        with self.assertRaises(ValueError):
            assert_no_insightface([{"nested": f"use_{bad_token}_buffalo"}])

        src = np.full((96, 128, 3), 180, dtype=np.uint8)
        src[28:42, 42:86] = (40, 36, 38)  # dark eye line
        out = render_liveportrait_silent_clip(src, 12, shot_id="S02", fps=24.0, room_tone_dbfs=-42.0, seed=7)
        self.assertEqual(len(out["frames"]), 12)
        self.assertEqual(out["frames"][0].shape, (96, 128, 3))
        self.assertGreater(out["telemetry"]["blink_frames"], 0)
        self.assertFalse(out["telemetry"]["requires_insightface"])
        self.assertTrue(out["telemetry"]["mute_native_audio"])
        self.assertEqual(out["audio_pcm"].shape[1], 2)
        self.assertAlmostEqual(out["telemetry"]["actual_room_tone_rms_dbfs"], -42.0, delta=1.5)
        json.dumps(out["telemetry"], ensure_ascii=False, allow_nan=False)

    def test_compiler_paper_contract_cache_apache_only_and_jl_cuts(self) -> None:
        vault = (_asset("lead_1", "character", _SHA_A), _asset("bell_1", "prop", _SHA_B))
        s1 = ShotNodeV3(
            "S01", "hook_card", 24, "tier_1_code_only", "hyperframes_html",
            "Minimal title card over pale rice paper texture",
            code_scene_spec={"scene_kind": "title_hook_card", "title": "BELL"},
            director_rationale="v1 rationale",
        )
        s2 = ShotNodeV3(
            "S02", "silent_reaction", 24, "tier_4_pure_diffusion", "liveportrait_silent",
            "Close gaze held steady beside bronze rim in soft daylight",
            callback_prop_id="bell_1",
            audio_in_offset_ms=-250,
        )
        s3 = ShotNodeV3(
            "S03", "dialogue_turn", 32, "tier_4_pure_diffusion", "wan22_ti2v_5b",
            "Lead steps forward slowly and speaks calmly across the courtyard",
            has_dialogue=True, speaker_id="lead_1", dialogue_text="Listen carefully.",
            audio_out_tail_ms=400,
        )
        g1 = ShotGraphV3(
            "g_ink", "Mountain Bell", "An ink-wash fable about a bronze bell",
            "apache_only", "ink_wash_shanhai", (s1, s2, s3),
            region="DE", target_canvas=(3840, 2160), fps=24.0, asset_vault=vault,
            edges=(DependencyEdgeV3("S01", "S02", "eye_trace"), DependencyEdgeV3("S02", "S03", "callback_prop")),
        )
        h3_calls: list[str] = []
        compiler = HybridShotGraphCompiler(h3_adapter=lambda sh, _g: (h3_calls.append(sh.shot_id), {"status": "h3"})[1])
        led1 = compiler.compile(g1, apache_only=True, region="DE")
        self.assertEqual(h3_calls, [])
        self.assertEqual(led1["render_order"], ["S01", "S02", "S03"])
        self.assertEqual(led1["rendered_shots"], ["S01", "S02", "S03"])
        self.assertEqual(led1["upscale_bypassed_shots"], ["S01"])
        # Verify J-cut pre-lap (S02) and L-cut tail (S03).
        s2_span, s3_span = led1["audio_spans"][1], led1["audio_spans"][2]
        self.assertTrue(s2_span["j_cut_prelap"])
        self.assertLess(s2_span["audio_start_ms"], s2_span["visual_start_ms"])
        self.assertTrue(s3_span["l_cut_tail"])
        self.assertGreater(s3_span["audio_end_ms"], s3_span["visual_end_ms"])
        json.dumps(led1, ensure_ascii=False, allow_nan=False)

        # Edit S01 rationale only (unchanged hash) + change S03 dialogue (only S03 rerenders).
        s1_same = ShotNodeV3(
            "S01", "hook_card", 24, "tier_1_code_only", "hyperframes_html",
            "Minimal title card over pale rice paper texture",
            code_scene_spec={"scene_kind": "title_hook_card", "title": "BELL"},
            director_rationale="v2 edited rationale only",
        )
        s3_new = ShotNodeV3(
            "S03", "dialogue_turn", 32, "tier_4_pure_diffusion", "wan22_ti2v_5b",
            "Lead steps forward slowly and speaks calmly across the courtyard",
            has_dialogue=True, speaker_id="lead_1", dialogue_text="Hear that second chime.",
            audio_out_tail_ms=400,
        )
        g2 = ShotGraphV3(
            "g_ink", "Mountain Bell", "An ink-wash fable about a bronze bell",
            "apache_only", "ink_wash_shanhai", (s1_same, s2, s3_new),
            region="DE", target_canvas=(3840, 2160), fps=24.0, asset_vault=vault,
            edges=(DependencyEdgeV3("S01", "S02", "eye_trace"), DependencyEdgeV3("S02", "S03", "callback_prop")),
        )
        led2 = compiler.compile(g2, prev_graph=g1, cached_results=led1["shot_results"], apache_only=True, region="DE")
        self.assertEqual(led2["cached_shots"], ["S01", "S02"])
        self.assertEqual(led2["rendered_shots"], ["S03"])
        self.assertEqual(led2["upscale_bypassed_shots"], ["S01"])
        self.assertEqual(h3_calls, [])
        json.dumps(led2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
