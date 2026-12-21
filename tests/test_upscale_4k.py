"""Offline CPU tests for koma_h3.runtime.anime_cadence_engine & upscale_4k."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from koma_h3.runtime.anime_cadence_engine import (  # noqa: E402
    REAL_ANIME_BENCHMARKS,
    apply_anime_cadence,
    compare_cadence_to_benchmarks,
    compute_cadence_telemetry,
    plan_cadence_indices,
)
from koma_h3.runtime.h3_graph import validate_workflow_json  # noqa: E402
from koma_h3.runtime.upscale_4k import (  # noqa: E402
    RESOLUTION_TIERS,
    apply_satsuei_4k_polish_frame,
    build_4k_crop_ab_sheet,
    build_real_cugan_upscale_workflow,
    build_seedvr2_upscale_workflow,
    resolve_target_resolution,
    upscale_to_target,
)


def _sample_manifest_with_upscalers() -> dict:
    return {
        "roles": {
            "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K.gguf", "loader": "UnetLoaderGGUFDynamicVRAM"},
            "text_encoder": {"filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
            "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
            "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
            "seedvr2_dit": {"filename": "seedvr2_3b_fp8.safetensors", "loader": "UNETLoader"},
            "seedvr2_vae": {"filename": "seedvr2_ema_vae_fp16.safetensors", "loader": "VAELoader"},
            "real_cugan_2x": {"filename": "2xHFA2kReal-CUGAN.safetensors", "loader": "UpscaleModelLoader"},
        }
    }


def _make_synthetic_mp4(path: Path, n_frames: int = 24, w: int = 160, h: int = 96) -> None:
    import cv2

    from koma_h3._compat.io_utils import find_ffmpeg

    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise unittest.SkipTest("ffmpeg unavailable")
    cmd = [
        str(ffmpeg), "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
        "-shortest", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "32000", "-ac", "2",
        str(path),
    ]
    import tempfile

    with tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)
        assert proc.stdin is not None
        for i in range(n_frames):
            frame = np.full((h, w, 3), (30, 45, 70), dtype=np.uint8)
            x = (i * 5) % (w - 20)
            cv2.rectangle(frame, (x, 20), (x + 18, 60), (220, 180, 140), -1)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        rc = proc.wait()
        err_fh.seek(0)
        assert rc == 0, err_fh.read().decode("utf-8", "replace")[-400:]
    assert path.is_file()


class TestUpscale4KAndCadence(unittest.TestCase):
    def test_zero_top_level_torch_import_subprocess(self) -> None:
        code = (
            "import sys; "
            "import koma_h3.runtime.anime_cadence_engine; "
            "import koma_h3.runtime.upscale_4k; "
            "assert 'torch' not in sys.modules, 'torch leaked!'"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        res = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_cadence_indices_and_telemetry(self) -> None:
        self.assertEqual(plan_cadence_indices(6, mode="on2s"), [0, 0, 2, 2, 4, 4])
        self.assertEqual(plan_cadence_indices(6, mode="on3s"), [0, 0, 0, 3, 3, 3])
        idx_ad = plan_cadence_indices(24, mode="adaptive_hold", motion_scores=[0.002] * 10 + [0.05] * 6 + [0.003] * 7, target_eff_dps=11.65)
        self.assertEqual(len(idx_ad), 24)
        self.assertEqual(idx_ad[0], 0)

        # Synthetic 24-frame sequence with unique frame every step -> eff_dps ~ 24
        frames_1s = np.zeros((24, 32, 32, 3), dtype=np.float32)
        for i in range(24):
            frames_1s[i, :, i % 32, :] = 1.0
        tel_1s = compute_cadence_telemetry(frames_1s, fps=24.0)
        self.assertAlmostEqual(tel_1s["effective_drawings_per_sec"], 24.0, places=1)
        self.assertFalse(tel_1s["in_real_anime_band"])

        # Resample to on-2s -> eff_dps ~ 12.0 (right inside real-anime band 10.89..13.36!)
        frames_2s = frames_1s[plan_cadence_indices(24, mode="on2s")]
        tel_2s = compute_cadence_telemetry(frames_2s, fps=24.0)
        self.assertAlmostEqual(tel_2s["effective_drawings_per_sec"], 12.0, places=1)
        self.assertEqual(tel_2s["on_2s_pct"], 100.0)
        self.assertTrue(tel_2s["in_real_anime_band"])

        cmp = compare_cadence_to_benchmarks(tel_2s)
        self.assertTrue(cmp["in_band"])
        self.assertEqual(cmp["nearest_benchmark"], "watanare")
        self.assertIn("hyouka", REAL_ANIME_BENCHMARKS)

    def test_seedvr2_and_real_cugan_workflows(self) -> None:
        manifest = _sample_manifest_with_upscalers()
        wf_svr = build_seedvr2_upscale_workflow(manifest, "clip.mp4", target_width=3840, target_height=2160, frames_per_chunk=6)
        self.assertEqual(validate_workflow_json(wf_svr), [])
        chunk_node = next(n for n in wf_svr.values() if n["class_type"] == "SeedVR2TemporalChunk")
        # 6 snapped down to 4n+1 -> 5
        self.assertEqual(chunk_node["inputs"]["chunking_mode.frames_per_chunk"], 5)
        self.assertTrue(any(n["class_type"] == "SeedVR2Preprocess" for n in wf_svr.values()))
        self.assertTrue(any(n["class_type"] == "SeedVR2Conditioning" for n in wf_svr.values()))
        self.assertTrue(any(n["class_type"] == "SeedVR2TemporalMerge" for n in wf_svr.values()))
        self.assertTrue(any(n["class_type"] == "SeedVR2PostProcessing" for n in wf_svr.values()))
        json.dumps(wf_svr, allow_nan=False)

        wf_cug = build_real_cugan_upscale_workflow(manifest, "clip.mp4", target_width=3840, target_height=2160, passes=2)
        self.assertEqual(validate_workflow_json(wf_cug), [])
        self.assertEqual(sum(1 for n in wf_cug.values() if n["class_type"] == "ImageUpscaleWithModel"), 2)
        self.assertEqual(resolve_target_resolution("4k"), RESOLUTION_TIERS["4k"])

    def test_satsuei_polish_and_streaming_pipeline(self) -> None:
        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        img[10:20, 10:20] = 250
        out = apply_satsuei_4k_polish_frame(img, bloom_strength=0.06, sharpen_amount=0.16, grain_std=0.004, seed=7)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(float(out[10:20, 21:25].mean()), float(img[10:20, 21:25].mean()))

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.mp4"
            cad = Path(td) / "cad.mp4"
            up = Path(td) / "up.mp4"
            sheet = Path(td) / "crop.png"
            _make_synthetic_mp4(src, n_frames=24, w=160, h=96)

            c_res = apply_anime_cadence(src, cad, mode="on2s", audio_limit_dbfs=-1.0)
            self.assertEqual(c_res["frame_count"], 24)
            self.assertTrue(cad.is_file())
            self.assertAlmostEqual(c_res["after"]["effective_drawings_per_sec"], 12.0, delta=1.5)

            u_res = upscale_to_target(src, up, target_resolution=(320, 180), upscaler="real_cugan", use_gpu=False, satsuei_polish=True)
            self.assertEqual(u_res["status"], "success")
            self.assertEqual((u_res["width"], u_res["height"]), (320, 180))
            self.assertTrue(up.is_file())

            s_res = build_4k_crop_ab_sheet([("src", src), ("up", up)], sheet, frame_index=6, tile_size=128)
            self.assertTrue(sheet.is_file())
            self.assertEqual(len(s_res["panels"]), 2)


if __name__ == "__main__":
    unittest.main()
