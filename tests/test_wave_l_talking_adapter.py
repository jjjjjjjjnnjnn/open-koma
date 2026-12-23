"""Wave L (v1.0.0-rc3) talking/acting adapter, extra_loras & release gate tests.

Pure CPU, zero downloads, zero network, zero top-level
torch/onnxruntime/cv2/scipy/PIL imports.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.runtime.h3_graph import (
    build_ref2va_with_frame0_guide_workflow,
    build_ref2va_workflow,
    validate_workflow_json,
)
from koma_h3.runtime.native_engine import NativeFilmEngine
from koma_h3.runtime.talking_acting_adapter import (
    APACHE_2_LICENSE_ID,
    DITTO_CORE_CONFIG_FILES,
    DITTO_CORE_ONNX_FILES,
    FORBIDDEN_DITTO_MODEL_SUBSTRINGS,
    MINIMAX_H3_LICENSE_ID,
    DittoTalkingHeadAdapter,
    KuchipakuFallbackAdapter,
    MiniMaxH3Ref2VAAdapter,
    TalkingActingBackendProtocol,
    TalkingActingRequest,
    TalkingActingResult,
    discover_local_ditto_models,
    quantize_talking_frames_on_twos,
    select_talking_acting_backend,
    validate_ditto_model_path,
)

_BANNED_TOP_LEVEL = frozenset({
    "torch",
    "onnxruntime",
    "cv2",
    "scipy",
    "PIL",
    "diffusers",
    "transformers",
    "voxcpm",
    "qwen_tts",
    "soundfile",
})

_OWNED_FILES: tuple[str, ...] = (
    "koma_h3/runtime/talking_acting_adapter.py",
    "koma_h3/runtime/h3_graph.py",
    "koma_h3/runtime/native_engine.py",
    "tests/test_wave_l_talking_adapter.py",
)

_FORBIDDEN_REPO_TOKEN = "video" + "_" + "studio"


def _sample_manifest() -> dict[str, dict[str, dict[str, object]]]:
    return {
        "models": {
            "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K.gguf", "loader": "UnetLoaderGGUF"},
            "text_encoder": {
                "filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "loader": "CLIPLoader",
                "clip_type": "minimax",
            },
            "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
            "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
            "turbo_lora_8step": {
                "filename": "minimax_h3_turbo_8step.safetensors",
                "loader": "LoraLoaderModelOnly",
                "strength": 1.0,
            },
        }
    }


def _populate_ditto_dir(root: Path, *, include_forbidden: bool = True) -> None:
    onnx_dir = root / "ditto_onnx"
    cfg_dir = root / "ditto_cfg"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in DITTO_CORE_ONNX_FILES:
        (onnx_dir / name).write_bytes(b"ONNX")
    for name in DITTO_CORE_CONFIG_FILES:
        (cfg_dir / name).write_bytes(b"PKL")
    if include_forbidden:
        (onnx_dir / "insightface_det.onnx").write_bytes(b"BLOCKED")
        (onnx_dir / "det_10g.onnx").write_bytes(b"BLOCKED")
        (onnx_dir / "2d106det.onnx").write_bytes(b"BLOCKED")
        (onnx_dir / "libgrid_sample_3d_plugin.so").write_bytes(b"BLOCKED")


class TestH3GraphExtraLoras(unittest.TestCase):
    def test_default_invariance_when_extra_loras_empty(self) -> None:
        manifest = _sample_manifest()
        wf_ref_default = build_ref2va_workflow(manifest, "prompt", steps=8, ref_images=["a.png"])
        wf_ref_empty = build_ref2va_workflow(manifest, "prompt", steps=8, ref_images=["a.png"], extra_loras=())
        self.assertEqual(wf_ref_default, wf_ref_empty)
        self.assertEqual(validate_workflow_json(wf_ref_empty), [])

        wf_f0_default = build_ref2va_with_frame0_guide_workflow(
            manifest, "prompt", frame0_image="f0.png", ref_images=["a.png"], steps=12
        )
        wf_f0_empty = build_ref2va_with_frame0_guide_workflow(
            manifest, "prompt", frame0_image="f0.png", ref_images=["a.png"], steps=12, extra_loras=()
        )
        self.assertEqual(wf_f0_default, wf_f0_empty)
        self.assertEqual(validate_workflow_json(wf_f0_empty), [])

    def test_extra_loras_chain_on_model_branch(self) -> None:
        manifest = _sample_manifest()
        extras = (
            ("anime2d_h3_v1_final.safetensors", 0.75),
            ("sk_anime_style_v1.0.safetensors", 0.40),
        )
        wf_ref = build_ref2va_workflow(
            manifest,
            "prompt",
            steps=8,
            use_turbo=True,
            ref_images=["char.png"],
            extra_loras=extras,
        )
        self.assertEqual(validate_workflow_json(wf_ref), [])
        loras = [
            (nid, node)
            for nid, node in wf_ref.items()
            if node["class_type"] == "LoraLoaderModelOnly"
        ]
        self.assertEqual(len(loras), 3)
        (n_t, turbo), (n_1, l1), (n_2, l2) = loras
        self.assertEqual(l1["inputs"]["lora_name"], "anime2d_h3_v1_final.safetensors")
        self.assertAlmostEqual(l1["inputs"]["strength_model"], 0.75)
        self.assertEqual(l1["inputs"]["model"], [n_t, 0])
        self.assertEqual(l2["inputs"]["lora_name"], "sk_anime_style_v1.0.safetensors")
        self.assertAlmostEqual(l2["inputs"]["strength_model"], 0.40)
        self.assertEqual(l2["inputs"]["model"], [n_1, 0])
        shift_node = next(n for n in wf_ref.values() if n["class_type"] == "MiniMaxH3SigmaShift")
        self.assertEqual(shift_node["inputs"]["model"], [n_2, 0])

        wf_f0 = build_ref2va_with_frame0_guide_workflow(
            manifest,
            "prompt",
            frame0_image="f0.png",
            ref_images=["char.png"],
            steps=12,
            extra_loras=extras,
        )
        self.assertEqual(validate_workflow_json(wf_f0), [])
        f0_loras = [
            (nid, node)
            for nid, node in wf_f0.items()
            if node["class_type"] == "LoraLoaderModelOnly"
        ]
        self.assertEqual(len(f0_loras), 2)
        dit_id = next(nid for nid, n in wf_f0.items() if n["class_type"] == "UnetLoaderGGUFDynamicVRAM")
        self.assertEqual(f0_loras[0][1]["inputs"]["model"], [dit_id, 0])
        self.assertEqual(f0_loras[1][1]["inputs"]["model"], [f0_loras[0][0], 0])
        f0_shift = next(n for n in wf_f0.values() if n["class_type"] == "MiniMaxH3SigmaShift")
        self.assertEqual(f0_shift["inputs"]["model"], [f0_loras[1][0], 0])
        self.assertTrue(any(n["class_type"] == "MiniMaxH3AddGuide" for n in wf_f0.values()))

    def test_extra_loras_validation(self) -> None:
        manifest = _sample_manifest()
        bad_cases = (
            "not_a_sequence.safetensors",
            (("", 0.5),),
            (("ok.safetensors", float("nan")),),
            (("ok.safetensors", True),),
            (("only_one_element",),),
        )
        for bad in bad_cases:
            with self.assertRaises(ValueError, msg=repr(bad)):
                build_ref2va_workflow(manifest, "prompt", extra_loras=bad)  # type: ignore[arg-type]


class TestTalkingActingAdapters(unittest.TestCase):
    def test_forbidden_constants_and_protocol(self) -> None:
        self.assertEqual(
            FORBIDDEN_DITTO_MODEL_SUBSTRINGS,
            ("insightface_det", "det_10g", "2d106det", "libgrid_sample_3d_plugin"),
        )
        h3 = MiniMaxH3Ref2VAAdapter(manifest=_sample_manifest())
        ditto = DittoTalkingHeadAdapter()
        kuchi = KuchipakuFallbackAdapter()
        for adapter in (h3, ditto, kuchi):
            self.assertIsInstance(adapter, TalkingActingBackendProtocol)
        self.assertEqual(h3.license_id, MINIMAX_H3_LICENSE_ID)
        self.assertFalse(h3.fast_disk)
        self.assertEqual(ditto.license_id, APACHE_2_LICENSE_ID)
        self.assertEqual(kuchi.backend_id, "kuchipaku_fallback")
        self.assertEqual(kuchi.license_id, APACHE_2_LICENSE_ID)

    def test_select_talking_acting_backend_and_apache_guard(self) -> None:
        # Default auto selects MiniMax-H3 when apache_only=False and H3 is available.
        sel_auto_h3 = select_talking_acting_backend(
            "auto", apache_only=False, h3_available=True, ditto_available=True, h3_manifest=_sample_manifest()
        )
        self.assertIsInstance(sel_auto_h3, MiniMaxH3Ref2VAAdapter)

        # Fallback to Ditto / Kuchipaku when H3 is unavailable.
        sel_auto_ditto = select_talking_acting_backend(
            "auto", apache_only=False, h3_available=False, ditto_available=True
        )
        self.assertIsInstance(sel_auto_ditto, DittoTalkingHeadAdapter)

        sel_auto_kuchi = select_talking_acting_backend(
            "auto", apache_only=False, h3_available=False, ditto_available=False
        )
        self.assertIsInstance(sel_auto_kuchi, KuchipakuFallbackAdapter)

        # apache_only=True NEVER returns MiniMaxH3Ref2VAAdapter.
        sel_ap_auto = select_talking_acting_backend(
            "auto", apache_only=True, h3_available=True, ditto_available=True
        )
        self.assertNotIsInstance(sel_ap_auto, MiniMaxH3Ref2VAAdapter)
        self.assertIsInstance(sel_ap_auto, DittoTalkingHeadAdapter)

        with self.assertRaises(ValueError):
            select_talking_acting_backend(
                "minimax_h3", apache_only=True, h3_available=True, ditto_available=True
            )

        # Opt-in explicit MiniMax-H3 works when apache_only=False and available.
        sel_h3 = select_talking_acting_backend(
            "minimax_h3",
            apache_only=False,
            h3_available=True,
            h3_manifest=_sample_manifest(),
            extra_loras=(("anime2d_h3_v1_final.safetensors", 0.65),),
        )
        self.assertIsInstance(sel_h3, MiniMaxH3Ref2VAAdapter)
        self.assertFalse(sel_h3.fast_disk)
        self.assertEqual(sel_h3.extra_loras, (("anime2d_h3_v1_final.safetensors", 0.65),))

        # Explicit H3 unavailable falls back deterministically.
        sel_h3_fb = select_talking_acting_backend(
            "minimax_h3", apache_only=False, h3_available=False, ditto_available=True
        )
        self.assertIsInstance(sel_h3_fb, DittoTalkingHeadAdapter)

        sel_ditto_fb = select_talking_acting_backend(
            "ditto", apache_only=True, ditto_available=False
        )
        self.assertIsInstance(sel_ditto_fb, KuchipakuFallbackAdapter)

        sel_kuchi = select_talking_acting_backend("kuchipaku_fallback", apache_only=True)
        self.assertIsInstance(sel_kuchi, KuchipakuFallbackAdapter)

        with self.assertRaises(ValueError):
            select_talking_acting_backend("nonexistent_backend")

    def test_discover_local_ditto_models_excludes_and_rejects_forbidden(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_ditto_") as td:
            root = Path(td)
            _populate_ditto_dir(root, include_forbidden=True)
            disc = discover_local_ditto_models(search_dirs=[root])
            self.assertTrue(disc["found"])
            self.assertTrue(disc["core_ready"])
            self.assertEqual(disc["missing_core_onnx"], [])
            self.assertEqual(disc["excluded_forbidden_count"], 4)
            self.assertEqual(disc["license_id"], APACHE_2_LICENSE_ID)
            all_kept = " ".join(
                list(disc["models"].keys())
                + list(disc["models"].values())
                + list(disc["onnx_files"])
                + list(disc["config_files"])
            ).lower()
            for token in FORBIDDEN_DITTO_MODEL_SUBSTRINGS:
                self.assertNotIn(token, all_kept)
            json.dumps(disc, ensure_ascii=False, allow_nan=False)

            adapter = DittoTalkingHeadAdapter(search_dirs=[root])
            plan = adapter.build_ditto_inference_plan(
                TalkingActingRequest(source_image="hero.png", driving_audio="line.wav", fps=24.0, on_twos_hold=2)
            )
            self.assertEqual(plan["status"], "plan_ready")
            self.assertEqual(plan["effective_fps"], 12.0)
            self.assertEqual(plan["excluded_forbidden_count"], 4)
            json.dumps(plan, ensure_ascii=False, allow_nan=False)

        for bad in (
            "models/insightface_det.onnx",
            "C:/tmp/DET_10G.onnx",
            "2d106det.onnx",
            "plugins/libgrid_sample_3d_plugin.so",
        ):
            with self.assertRaises(ValueError, msg=bad):
                validate_ditto_model_path(bad)
            with self.assertRaises(ValueError, msg=bad):
                DittoTalkingHeadAdapter(model_paths=[bad])
            with self.assertRaises(ValueError, msg=bad):
                DittoTalkingHeadAdapter().build_ditto_inference_plan(model_paths={"bad": bad})

    def test_quantize_talking_frames_on_twos(self) -> None:
        seq = ["f0", "f1", "f2", "f3", "f4"]
        self.assertEqual(quantize_talking_frames_on_twos(seq, hold=2), ["f0", "f0", "f2", "f2", "f4"])
        self.assertEqual(quantize_talking_frames_on_twos(seq, hold=3), ["f0", "f0", "f0", "f3", "f3"])
        self.assertEqual(quantize_talking_frames_on_twos(seq, hold=1), seq)
        self.assertEqual(quantize_talking_frames_on_twos([], hold=2), [])

        arr = np.arange(5 * 4 * 4 * 3, dtype=np.uint8).reshape(5, 4, 4, 3)
        q = DittoTalkingHeadAdapter.quantize_talking_frames_on_twos(arr, hold=2)
        self.assertEqual(q.shape, arr.shape)
        self.assertEqual(q.dtype, np.uint8)
        np.testing.assert_array_equal(q[0], arr[0])
        np.testing.assert_array_equal(q[1], arr[0])
        np.testing.assert_array_equal(q[2], arr[2])
        np.testing.assert_array_equal(q[3], arr[2])
        np.testing.assert_array_equal(q[4], arr[4])

        empty_arr = np.zeros((0, 4, 4, 3), dtype=np.uint8)
        self.assertEqual(quantize_talking_frames_on_twos(empty_arr, hold=2).shape, (0, 4, 4, 3))

        with self.assertRaises(ValueError):
            quantize_talking_frames_on_twos(seq, hold=0)
        with self.assertRaises(ValueError):
            quantize_talking_frames_on_twos(seq, hold=True)  # type: ignore[arg-type]

    def test_adapter_runs_and_lazy_onnxruntime_probe(self) -> None:
        h3 = MiniMaxH3Ref2VAAdapter(
            manifest=_sample_manifest(),
            extra_loras=(("anime2d_h3_v1_final.safetensors", 0.7),),
            fast_disk=False,
        )
        req = TalkingActingRequest(
            source_image="hero.png",
            driving_audio="line.wav",
            prompt="subject speaks",
            steps=8,
            out_path="out.mp4",
        )
        h3_res = h3.run(req, dry_run=True)
        self.assertIsInstance(h3_res, TalkingActingResult)
        self.assertEqual(h3_res.license_id, MINIMAX_H3_LICENSE_ID)
        self.assertFalse(h3_res.metadata["fast_disk"])
        self.assertNotIn("--fast-disk", h3_res.metadata["launch_args"])
        self.assertTrue(h3_res.metadata["workflow_compiled"])
        json.dumps(h3_res.to_dict(), ensure_ascii=False, allow_nan=False)

        # Lazy onnxruntime missing fallback.
        with mock.patch.dict(sys.modules, {"onnxruntime": None}):
            probe_miss = DittoTalkingHeadAdapter.probe_onnxruntime()
        self.assertFalse(probe_miss["available"])
        self.assertEqual(probe_miss["providers"], [])

        # Lazy onnxruntime present path via fake stub module.
        fake_ort = types.SimpleNamespace(__version__="1.20.0", get_available_providers=lambda: ["CPUExecutionProvider"])
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            probe_ok = DittoTalkingHeadAdapter.probe_onnxruntime()
        self.assertTrue(probe_ok["available"])
        self.assertEqual(probe_ok["providers"], ["CPUExecutionProvider"])

        # Kuchipaku CPU fallback computes timeline lazily.
        sr = 16000
        t = np.arange(sr, dtype=np.float32) / float(sr)
        audio = np.where((t >= 0.2) & (t < 0.7), 0.25 * np.sin(2.0 * np.pi * 420.0 * t), 0.0).astype(np.float32)
        k_res = KuchipakuFallbackAdapter().run(
            TalkingActingRequest(source_image="hero.png", audio_samples=audio, sr=sr, fps=24.0, on_twos_hold=2)
        )
        self.assertEqual(k_res.backend_id, "kuchipaku_fallback")
        self.assertEqual(k_res.license_id, APACHE_2_LICENSE_ID)
        self.assertEqual(k_res.metadata["status"], "timeline_computed")
        self.assertEqual(k_res.metadata["timeline"]["silent_mouth_twitch"], 0.0)
        json.dumps(k_res.to_dict(), ensure_ascii=False, allow_nan=False)


class TestNativeEngineWaveLReleaseGates(unittest.TestCase):
    def test_backward_compat_wave_k_call(self) -> None:
        blocks = [types.SimpleNamespace(block_id="b0"), types.SimpleNamespace(block_id="b1")]
        res = NativeFilmEngine.evaluate_multishot_release_gates(
            blocks=blocks,
            init_image_paths=["kf0.png", "kf1.png"],
        )
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["defect_codes"], [])
        self.assertTrue(res["distinct_shot_prompts"]["skipped"])
        self.assertTrue(res["coherence_audit"]["skipped"])
        self.assertEqual(res["face_stiffness_audits"], [])
        json.dumps(res, ensure_ascii=False, allow_nan=False)

    def test_wave_l_prompt_stiffness_and_coherence_gating(self) -> None:
        blocks = [types.SimpleNamespace(block_id="b0"), types.SimpleNamespace(block_id="b1")]
        seen_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def _fake_audit_prompts(
            shot_prompts: list[str],
            *,
            prompt_cache_keys: object = None,
            shot_ids: object = None,
        ) -> dict[str, object]:
            seen_calls.append(((tuple(shot_prompts),), {"prompt_cache_keys": prompt_cache_keys, "shot_ids": shot_ids}))
            dups = [("b0", "b1")] if len(set(shot_prompts)) < len(shot_prompts) else []
            return {
                "passed": not dups,
                "defects": ["reused_identical_motion_prompt"] if dups else [],
                "duplicate_prompt_pairs": dups,
                "duplicate_cache_key_pairs": [],
            }

        import koma_h3.critic.lip_and_freshness_audit as audit_mod

        with mock.patch.object(audit_mod, "audit_distinct_shot_prompts", _fake_audit_prompts, create=True):
            fail_res = NativeFilmEngine.evaluate_multishot_release_gates(
                blocks=blocks,
                init_image_paths=["kf0.png", "kf1.png"],
                shot_prompts=["same prompt", "same prompt"],
                prompt_cache_keys=["k0.pt", "k0.pt"],
                face_stiffness_audits=[{"passed": False, "defects": ["stiff_sticker_mouth_detected"]}],
                coherence_audit={"passed": False, "defects": ["outfit_swap_detected"]},
                require_wave_l_gates=True,
            )
            self.assertFalse(fail_res["passed"])
            self.assertIn("reused_identical_motion_prompt", fail_res["defect_codes"])
            self.assertIn("stiff_sticker_mouth_detected", fail_res["defect_codes"])
            self.assertIn("outfit_swap_detected", fail_res["defect_codes"])
            self.assertEqual(len(seen_calls), 1)
            self.assertEqual(seen_calls[0][1]["prompt_cache_keys"], ["k0.pt", "k0.pt"])
            self.assertEqual(seen_calls[0][1]["shot_ids"], ["b0", "b1"])

            pass_res = NativeFilmEngine.evaluate_multishot_release_gates(
                blocks=blocks,
                init_image_paths=["kf0.png", "kf1.png"],
                shot_prompts=["push in wide corridor", "close up smirk turn"],
                prompt_cache_keys=["k0.pt", "k1.pt"],
                face_stiffness_audits=[{"passed": True, "defects": []}],
                coherence_audit={"passed": True, "defects": []},
                require_wave_l_gates=True,
            )
            self.assertTrue(pass_res["passed"], pass_res)
            self.assertEqual(pass_res["defect_codes"], [])

        missing_res = NativeFilmEngine.evaluate_multishot_release_gates(
            blocks=blocks,
            init_image_paths=["kf0.png", "kf1.png"],
            require_wave_l_gates=True,
        )
        self.assertFalse(missing_res["passed"])
        self.assertIn("missing_distinct_shot_prompts_audit", missing_res["defect_codes"])
        self.assertIn("missing_face_stiffness_audit", missing_res["defect_codes"])
        self.assertIn("missing_coherence_audit", missing_res["defect_codes"])
        json.dumps(missing_res, ensure_ascii=False, allow_nan=False)


class TestWaveLHygieneAndLazyImports(unittest.TestCase):
    def test_utf8_no_bom_lf_zero_forbidden_literal_and_no_banned_imports(self) -> None:
        win_home_re = re.compile(r"[A-Za-z]:\\Users\\")
        posix_home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
        email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

        for rel in _OWNED_FILES:
            path = REPO_ROOT / rel
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CR in {rel}")
            text = raw.decode("utf-8")
            self.assertNotIn(_FORBIDDEN_REPO_TOKEN, text.lower(), f"Forbidden literal in {rel}")
            self.assertIsNone(win_home_re.search(text), f"Windows home path in {rel}")
            self.assertIsNone(posix_home_re.search(text), f"POSIX home path in {rel}")
            self.assertIsNone(email_re.search(text), f"Email in {rel}")
            tree = ast.parse(text, filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {node.module}")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                    and node.func.attr in ("dump", "dumps")
                ):
                    guarded = any(
                        kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                        for kw in node.keywords
                    )
                    self.assertTrue(guarded, f"{rel}:{node.lineno} lacks allow_nan=False")

    def test_clean_subprocess_import_loads_no_heavy_modules(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.runtime.talking_acting_adapter; "
            "import koma_h3.runtime.h3_graph; "
            "import koma_h3.runtime.native_engine; "
            "banned = {'torch', 'onnxruntime', 'cv2', 'scipy', 'PIL', 'diffusers', 'transformers', 'voxcpm', 'qwen_tts', 'soundfile'}; "
            "bad = sorted(m for m in banned if m in sys.modules); "
            "assert not bad, f'heavy modules imported: {bad}'; "
            "print('WAVE_L_TALKING_CLEAN_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("WAVE_L_TALKING_CLEAN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
