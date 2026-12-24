"""v2.1 Track C/D tests: ACE-Step 1.5 workflow builder & Real-CUGAN passes='auto'."""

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

from koma_h3.audio_acting import (
    ACESTEP15_DEFAULT_CKPT,
    ACESTEP15_EMPTY_LATENT_NODE,
    ACESTEP15_TEXT_ENCODE_NODE,
    build_acestep15_bgm_workflow,
)
from koma_h3.runtime.h3 import validate_workflow_json
from koma_h3.satsuei import resolve_real_cugan_passes


class TestV21AceStepAndUpscaleAuto(unittest.TestCase):
    def test_acestep15_workflow_matches_comfy_node_schema(self) -> None:
        wf = build_acestep15_bgm_workflow(
            "tense nocturnal anime shamisen and muted jazz bass",
            duration_s=15.0,
            bpm=112,
            steps=8,
            seed=7,
        )
        self.assertEqual(validate_workflow_json(wf), [])
        enc = next(n for n in wf.values() if n["class_type"] == ACESTEP15_TEXT_ENCODE_NODE)
        lat = next(n for n in wf.values() if n["class_type"] == ACESTEP15_EMPTY_LATENT_NODE)
        ckpt = next(n for n in wf.values() if n["class_type"] == "CheckpointLoaderSimple")
        save = next(n for n in wf.values() if n["class_type"] == "SaveAudioAdvanced")
        self.assertEqual(save["inputs"]["format"], "flac")
        wf_mp3 = build_acestep15_bgm_workflow("fast shamisen", save_format="mp3")
        save_mp3 = next(n for n in wf_mp3.values() if n["class_type"] == "SaveAudioAdvanced")
        self.assertEqual(save_mp3["inputs"]["format"], "mp3")
        self.assertEqual(save_mp3["inputs"]["format.quality"], "320k")
        self.assertEqual(ckpt["inputs"]["ckpt_name"], ACESTEP15_DEFAULT_CKPT)
        self.assertEqual(enc["inputs"]["bpm"], 112)
        self.assertEqual(enc["inputs"]["duration"], 15.0)
        self.assertEqual(enc["inputs"]["lyrics"], "[instrumental]")
        self.assertEqual(enc["inputs"]["timesignature"], "4")
        self.assertEqual(enc["inputs"]["keyscale"], "D minor")
        self.assertEqual(lat["inputs"]["seconds"], 15.0)
        self.assertEqual(lat["inputs"]["batch_size"], 1)
        json.dumps(wf, ensure_ascii=False, allow_nan=False)

        with self.assertRaises(ValueError):
            build_acestep15_bgm_workflow("bad key", keyscale="Z minor")

    def test_real_cugan_passes_auto_resolution(self) -> None:
        self.assertEqual(resolve_real_cugan_passes("auto", input_height=720, target_height=2160), 1)
        self.assertEqual(resolve_real_cugan_passes("auto", input_height=1080, target_height=2160), 1)
        self.assertEqual(resolve_real_cugan_passes("auto", input_height=480, target_height=2160), 2)
        self.assertEqual(resolve_real_cugan_passes("auto", input_height=720, target_height=4320), 2)
        self.assertEqual(resolve_real_cugan_passes(2, input_height=720, target_height=2160), 2)
        self.assertEqual(resolve_real_cugan_passes(1, input_height=480, target_height=2160), 1)
        with self.assertRaises(ValueError):
            resolve_real_cugan_passes("invalid", input_height=720, target_height=2160)

    def test_real_cugan_fails_fast_when_use_gpu_true_without_cuda(self) -> None:
        import subprocess
        import tempfile
        from unittest import mock
        from koma_h3._compat.io_utils import find_ffmpeg
        from koma_h3.satsuei.canonical_upscale import upscale_video_real_cugan_streaming

        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            self.skipTest("ffmpeg unavailable")
        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = False
        with tempfile.TemporaryDirectory() as td:
            src, dst, wt = Path(td) / "s.mp4", Path(td) / "d.mp4", Path(td) / "w.safetensors"
            wt.write_bytes(b"weights")
            subprocess.run(
                [str(ffmpeg), "-y", "-f", "lavfi", "-i", "testsrc=size=96x64:rate=24", "-t", "0.15", "-pix_fmt", "yuv420p", str(src)],
                capture_output=True, check=True,
            )
            with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaisesRegex(RuntimeError, "refusing silent CPU float16 stall"):
                    upscale_video_real_cugan_streaming(src, dst, model_path=wt, target_width=192, target_height=128, use_gpu=True)


if __name__ == "__main__":
    unittest.main()
