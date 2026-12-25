"""v2.1 Track B tests: H3 shot router, audio deduplication & cold-zone turbo 10-step wiring."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.runtime import h3 as h3_graph
from koma_h3.runtime.h3 import (
    H3ShotRoute,
    build_ref2va_with_frame0_guide_workflow,
    deduplicate_ref_and_guide_audios,
    resolve_h3_turbo_profile,
    resolve_manifest_loaders,
    route_h3_shot_profile,
    select_turbo_lora_for_steps,
    validate_workflow_json,
)


def _manifest() -> dict:
    return {
        "models": {
            "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K.gguf", "loader": "UnetLoaderGGUF"},
            "text_encoder": {"filename": "qwen3vl_32b_h3.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
            "video_vae": {"filename": "minimax_h3_video_vae.safetensors", "loader": "VAELoader"},
            "audio_vae": {"filename": "minimax_h3_audio_vae.safetensors", "loader": "VAELoader"},
            "turbo_lora_8step": {"filename": "turbo8.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
        }
    }


class TestV21H3ShotRouter(unittest.TestCase):
    def test_talking_closeup_contract_and_no_duplicate_audio(self) -> None:
        r = route_h3_shot_profile(
            "talking_closeup",
            has_dialogue=True,
            speech_duration_s=2.3,
            dialogue_lines=[{"speaker": "Akira", "text": "你刚才在撒谎吧。"}],
            overall_soundscape="Quiet ramen shop ambience, dry Mandarin speech",
            audio_bind_mode="guide_only",
        )
        self.assertIsInstance(r, H3ShotRoute)
        self.assertEqual(r.backend_model_route, "base_ref2va_dit")
        self.assertEqual(r.shift_video, 6.0)
        self.assertEqual(r.shift_audio, 4.0)
        self.assertEqual(r.steps, 10)
        self.assertEqual(r.scheduler, "simple")
        self.assertTrue(r.use_frame0_image_guide)
        self.assertTrue(r.deduplicate_audio_guide)
        self.assertEqual((r.frame_count - 5) % 17, 0)
        self.assertGreaterEqual(r.frame_count, round((2.3 + 0.30) * 24))
        self.assertIn("<d>[Mandarin Chinese]", r.compiled_prompt)
        self.assertNotIn("<|cutoff|>", r.compiled_prompt)
        self.assertNotIn("speech", r.overall_soundscape.lower())
        json.dumps(r.to_dict(), ensure_ascii=False, allow_nan=False)

        r_cut = route_h3_shot_profile(
            "talking_closeup",
            has_dialogue=True,
            speech_duration_s=1.8,
            dialogue_lines=[{"speaker": "Akira", "text": "你刚才——"}],
            use_cutoff_marker=True,
        )
        self.assertIn("<|cutoff|>", r_cut.compiled_prompt)

        with self.assertRaises(ValueError):
            route_h3_shot_profile(
                "talking_closeup", has_dialogue=True, speech_duration_s=1.5,
                steps=8, sampler_name="res_multistep", scheduler="beta",
            )
        with self.assertRaises(ValueError):
            route_h3_shot_profile(
                "talking_closeup", has_dialogue=True, speech_duration_s=1.5,
                steps=10, sampler_name="dpmpp_2m_sde", scheduler="karras",
            )

        with self.assertRaises(ValueError):
            route_h3_shot_profile("talking_closeup", has_dialogue=True, speech_duration_s=1.5, audio_bind_mode="both")

    def test_dynamic_action_and_silent_reaction_routes(self) -> None:
        act = route_h3_shot_profile("dynamic_action_insert", target_duration_s=1.8, action_backend="singularity_v3")
        self.assertEqual(act.backend_model_route, "singularity_v3")
        self.assertEqual(act.workflow_kind, "fl2va")
        self.assertEqual(act.scheduler, "beta")
        self.assertFalse(act.use_audio_guide_lock)
        self.assertEqual(act.audio_bind_mode, "none")
        self.assertTrue(act.extra_loras)
        self.assertAlmostEqual(act.extra_loras[0][1], 0.75, places=3)

        sil = route_h3_shot_profile(
            "silent_reaction",
            target_duration_s=1.6,
            overall_soundscape="Warm room tone, breath, dry dialogue line",
        )
        self.assertEqual(sil.backend_model_route, "base_ref2va_dit")
        self.assertFalse(sil.has_dialogue)
        self.assertNotIn("dialogue", sil.overall_soundscape.lower())
        self.assertIn("Silent reaction acting", sil.compiled_prompt)

    def test_frame0_workflow_deduplicates_audio_and_wires_10step_shift(self) -> None:
        refs, g = deduplicate_ref_and_guide_audios(["a.wav", "b.wav"], "a.wav", audio_bind_mode="guide_only")
        self.assertEqual(refs, ["b.wav"])
        self.assertEqual(g, "a.wav")

        refs2, g2 = deduplicate_ref_and_guide_audios(["b.wav"], "a.wav", audio_bind_mode="ref_only")
        self.assertEqual(refs2, ["b.wav", "a.wav"])
        self.assertIsNone(g2)

        m = _manifest()
        wf_guide = build_ref2va_with_frame0_guide_workflow(
            m, "test", frame0_image="f0.png", frame0_audio="line.wav",
            ref_audios=["line.wav", "voice_ref.wav"], steps=10,
            audio_bind_mode="guide_only", deduplicate_audio_guide=True,
        )
        self.assertEqual(validate_workflow_json(wf_guide), [])
        ref_node = next(n for n in wf_guide.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")
        guide_node = next(n for n in wf_guide.values() if n["class_type"] == "MiniMaxH3AddGuide")
        shift_node = next(n for n in wf_guide.values() if n["class_type"] == "MiniMaxH3SigmaShift")
        self.assertIn("audio", guide_node["inputs"])
        load_auds = {nid: n["inputs"]["audio"] for nid, n in wf_guide.items() if n["class_type"] == "LoadAudio"}
        ref_aud_files = [load_auds[v[0]] for k, v in ref_node["inputs"].items() if k.startswith("ref_audios.")]
        guide_aud_file = load_auds[guide_node["inputs"]["audio"][0]]
        self.assertNotIn(guide_aud_file, ref_aud_files)
        self.assertEqual((shift_node["inputs"]["shift_video"], shift_node["inputs"]["shift_audio"]), (6.0, 4.0))

        tp = resolve_h3_turbo_profile(10)
        self.assertEqual((tp["shift_video"], tp["shift_audio"]), (6.0, 4.0))
        loaders = resolve_manifest_loaders(m)
        self.assertIsNotNone(select_turbo_lora_for_steps(loaders, 10, use_turbo=True))
        self.assertTrue(hasattr(h3_graph, "route_h3_shot_profile"))


if __name__ == "__main__":
    unittest.main()
