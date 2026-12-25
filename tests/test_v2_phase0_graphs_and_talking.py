"""Phase 0 tests for H3 split, PrefixStream, pi-H3, and talking-head adapters.

Pure CPU, zero downloads, zero network, zero top-level heavy imports.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.runtime import h3 as h3_graph, talking_acting_adapter
from koma_h3.runtime.h3 import (
    MINIMAX_H3_EXCLUDED_TERRITORIES,
    MINIMAX_H3_LICENSE_DISCLAIMER,
    MINIMAX_H3_LICENSE_ID,
    LatentUpscaleRefineSpec,
    build_ref2va_workflow,
    compile_h3_ref2va_prompt,
    find_negative_prohibition_terms,
    format_dialogue_utterance,
    infer_dialogue_language,
    resolve_h3_sigma_shifts,
    resolve_h3_turbo_profile,
    resolve_manifest_loaders,
    resolve_portable_gguf_loader,
    select_turbo_lora_for_steps,
    to_affirmative_prompt,
    validate_workflow_json,
)
from koma_h3.runtime.pi_h3_graph import (
    PI_H3_ADAPTER_LOADER_NODE,
    PI_H3_DEFAULT_DWD_ADAPTERS,
    PI_H3_DWD_DECODE_NODE,
    PI_H3_MODEL_SAMPLING_NODE,
    PI_H3_PIFLOW_LOADER_GGUF_NODE,
    PI_H3_PIFLOW_LOADER_NODE,
    PI_H3_SIGMA_SHIFT_NODE,
    build_pi_h3_workflow,
    pi_h3_runtime_metadata,
)
from koma_h3.runtime.prefix_stream_graph import (
    PREFIX_STREAM_DECODE_NODE,
    PREFIX_STREAM_SAVE_LATENT_NODE,
    PREFIX_STREAM_TRIM_NODE,
    build_prefix_stream_workflow,
    prefix_stream_runtime_metadata,
)
from koma_h3.runtime.talking import (
    FORBIDDEN_DITTO_MODEL_SUBSTRINGS,
    INFINITETALK_NODE,
    DittoPyTorchCudaContract,
    DittoTalkingHeadAdapter,
    InfiniteTalkTalkingActingAdapter,
    KuchipakuFallbackAdapter,
    TalkingActingRequest,
    build_infinitetalk_workflow,
    require_cuda_onnx_providers,
)

_BANNED_TOP_LEVEL = frozenset({
    "torch", "scipy", "cv2", "PIL", "onnxruntime", "diffusers", "transformers",
    "voxcpm", "qwen_tts", "soundfile",
})
_FORBIDDEN_TOKEN = "video" + "_" + "studio"
_PHASE0_FILES: tuple[tuple[str, int], ...] = (
    ("koma_h3/runtime/h3/__init__.py", 250),
    ("koma_h3/runtime/h3/h3_prompt.py", 480),
    ("koma_h3/runtime/h3/h3_loaders.py", 480),
    ("koma_h3/runtime/h3/h3_workflows.py", 480),
    ("koma_h3/runtime/h3/__init__.py", 250),
    ("koma_h3/runtime/prefix_stream_graph.py", 500),
    ("koma_h3/runtime/pi_h3_graph.py", 500),
    ("koma_h3/runtime/talking/__init__.py", 250),
    ("koma_h3/runtime/talking/ditto_cuda_backend.py", 380),
    ("koma_h3/runtime/talking/infinitetalk_adapter.py", 380),
    ("koma_h3/runtime/talking/kuchipaku_draft.py", 380),
    ("koma_h3/runtime/talking_acting_adapter.py", 250),
)


def _sample_manifest(**extra_models: dict[str, object]) -> dict[str, dict[str, object]]:
    models: dict[str, dict[str, object]] = {
        "dit": {"filename": "minimax_h3_ref2va_pruned-Q4_K.gguf", "loader": "UnetLoaderGGUF"},
        "text_encoder": {"filename": "qwen3vl_32b_h3.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
        "video_vae": {"filename": "minimax_h3_video_vae.safetensors", "loader": "VAELoader"},
        "audio_vae": {"filename": "minimax_h3_audio_vae.safetensors", "loader": "VAELoader"},
        "turbo_lora_4step": {"filename": "turbo4.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
        "turbo_lora_8step": {"filename": "turbo8.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
    }
    models.update(extra_models)
    return {"models": models}


class TestPrefixStreamFixes(unittest.TestCase):
    def test_no_double_trim_ref_cap_turbo_save_and_dead_params_removed(self) -> None:
        sig = inspect.signature(build_prefix_stream_workflow)
        self.assertNotIn("highlight_ceiling", sig.parameters)
        self.assertNotIn("shadow_floor", sig.parameters)
        self.assertEqual(sig.parameters["anchor_sink_mode"].default, "Off (Default)")

        manifest = _sample_manifest()
        wf = build_prefix_stream_workflow(
            manifest,
            "continue scene",
            steps=8,
            prev_latent_file="clip_00001.safetensors",
            ref_audios=["a1.wav", "a2.wav", "a3.wav", "a4.wav", "a5.wav"],
        )
        self.assertEqual(validate_workflow_json(wf), [])
        classes = [n["class_type"] for n in wf.values()]
        self.assertIn(PREFIX_STREAM_DECODE_NODE, classes)
        self.assertNotIn(PREFIX_STREAM_TRIM_NODE, classes)
        self.assertIn(PREFIX_STREAM_SAVE_LATENT_NODE, classes)
        self.assertIn("LoraLoaderModelOnly", classes)

        lora = next(n for n in wf.values() if n["class_type"] == "LoraLoaderModelOnly")
        self.assertNotIn("clip", lora["inputs"])
        self.assertNotIn("strength_clip", lora["inputs"])
        self.assertEqual(lora["inputs"]["lora_name"], "turbo8.safetensors")

        cond = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")
        ref_aud_keys = sorted(k for k in cond["inputs"] if k.startswith("ref_audios."))
        self.assertEqual(ref_aud_keys, ["ref_audios.ref_audio_0", "ref_audios.ref_audio_1", "ref_audios.ref_audio_2"])

        cfg = next(n for n in wf.values() if n["class_type"] == "MiniMaxPrefixCacheConfig")
        self.assertEqual(cfg["inputs"]["anchor_sink_mode"], "Off (Default)")
        self.assertEqual(cfg["inputs"]["tail_noise_aug"], 0.0)

        save_lat = next(n for n in wf.values() if n["class_type"] == PREFIX_STREAM_SAVE_LATENT_NODE)
        self.assertEqual(save_lat["inputs"]["clip_index"], 2)

        dec_id = next(nid for nid, n in wf.items() if n["class_type"] == PREFIX_STREAM_DECODE_NODE)
        create = next(n for n in wf.values() if n["class_type"] == "CreateVideo")
        self.assertEqual(create["inputs"]["images"], [dec_id, 0])
        self.assertEqual(create["inputs"]["audio"], [dec_id, 1])

        wf_12 = build_prefix_stream_workflow(manifest, "base dense", steps=12)
        self.assertNotIn("LoraLoaderModelOnly", {n["class_type"] for n in wf_12.values()})
        self.assertFalse(prefix_stream_runtime_metadata()["chains_redundant_trim_after_context_decode"])


class TestPiH3Fixes(unittest.TestCase):
    def test_adapter_chain_ref_cap_decode_mode_and_no_shift_clobber(self) -> None:
        manifest = _sample_manifest()
        wf = build_pi_h3_workflow(
            manifest,
            "rain shot",
            steps=4,
            decode_mode="dwd",
            ref_audios=["a1.wav", "a2.wav", "a3.wav", "a4.wav"],
        )
        self.assertEqual(validate_workflow_json(wf), [])
        classes = {n["class_type"] for n in wf.values()}
        self.assertIn(PI_H3_ADAPTER_LOADER_NODE, classes)
        self.assertIn(PI_H3_DWD_DECODE_NODE, classes)
        self.assertIn(PI_H3_SIGMA_SHIFT_NODE, classes)
        self.assertNotIn(PI_H3_MODEL_SAMPLING_NODE, classes)

        adapter = next(n for n in wf.values() if n["class_type"] == PI_H3_ADAPTER_LOADER_NODE)
        self.assertEqual(adapter["inputs"]["adapter_name"], PI_H3_DEFAULT_DWD_ADAPTERS[4])

        cond = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")
        self.assertEqual(
            sorted(k for k in cond["inputs"] if k.startswith("ref_audios.")),
            ["ref_audios.ref_audio_0", "ref_audios.ref_audio_1", "ref_audios.ref_audio_2"],
        )

        # Legacy conflict fixed: explicit use_dwd_decode=False overrides use_dwd_head=True.
        wf_vae = build_pi_h3_workflow(manifest, "vae shot", use_dwd_head=True, use_dwd_decode=False)
        self.assertIn("VAEDecode", {n["class_type"] for n in wf_vae.values()})
        self.assertNotIn(PI_H3_DWD_DECODE_NODE, {n["class_type"] for n in wf_vae.values()})

        # Explicit piflow sampling mode uses ModelSamplingPiFlow without MiniMaxH3SigmaShift.
        wf_pf = build_pi_h3_workflow(manifest, "pf mode", model_sampling_mode="piflow", use_piflow_loader=True)
        pf_classes = {n["class_type"] for n in wf_pf.values()}
        self.assertIn(PI_H3_PIFLOW_LOADER_GGUF_NODE, pf_classes)
        self.assertIn(PI_H3_MODEL_SAMPLING_NODE, pf_classes)
        self.assertNotIn(PI_H3_SIGMA_SHIFT_NODE, pf_classes)

        sf_manifest = _sample_manifest(dit={"filename": "minimax_h3_fl2va_int8.safetensors", "loader": "UNETLoader"})
        wf_sf = build_pi_h3_workflow(sf_manifest, "sf piflow", use_piflow_loader=True)
        self.assertIn(PI_H3_PIFLOW_LOADER_NODE, {n["class_type"] for n in wf_sf.values()})

        with self.assertRaisesRegex(ValueError, "FL2VA"):
            build_pi_h3_workflow(manifest, "bad fl2va", mode="fl2va", decode_mode="dwd")
        with self.assertRaises(ValueError):
            build_pi_h3_workflow(manifest, "bad decode", decode_mode="invalid")
        with self.assertRaises(ValueError):
            build_pi_h3_workflow(manifest, "conflict", decode_mode="vae", use_dwd_decode=True)
        self.assertEqual(pi_h3_runtime_metadata()["max_ref_audios"], 3)


class TestH3SplitAndFixes(unittest.TestCase):
    def test_dialogue_language_affirmative_turbo11_shifts_and_portable_gguf(self) -> None:
        utt = format_dialogue_utterance("Akira", "雨要停了。", tone="calm", language="Mandarin Chinese", voice_label="Akira's voice", cutoff=True)
        self.assertEqual(utt, "Akira (calm) speaks: <d>[Mandarin Chinese in Akira's voice] 雨要停了。</d><|cutoff|>")
        self.assertEqual(infer_dialogue_language("雨止むかな"), "Japanese")
        self.assertEqual(infer_dialogue_language("비를 피하자"), "Korean")
        self.assertEqual(infer_dialogue_language("Regen fällt über die Brücke"), "German")
        self.assertEqual(format_dialogue_utterance("Ren", "Stay still.", auto_language=True), "Ren speaks: <d>[English] Stay still.</d>")

        bad_prompt = "No flicker, avoid blur, don't morph hands, 不要闪烁, crisp anime eyes."
        self.assertTrue(find_negative_prohibition_terms(bad_prompt))
        aff = to_affirmative_prompt(bad_prompt)
        self.assertIn("steady temporal consistency", aff)
        self.assertIn("crisp focused linework", aff)
        self.assertNotIn("don't morph", aff.lower())
        compiled = compile_h3_ref2va_prompt(
            subject_definitions=["<Picture 1> Akira"],
            summary="No flicker rooftop stand.",
            retention_analysis=["Keep coat."],
            detailed_description=["0-5s calm gaze."],
            overall_soundscape="Rain patter.",
            dialogue_lines=[{"speaker": "Akira", "text": "走吧。"}],
            affirmative_only=True,
            auto_language=True,
        )
        self.assertIn("<d>[Mandarin Chinese] 走吧。</d>", compiled)
        self.assertNotIn("No flicker", compiled)

        manifest = _sample_manifest()
        loaders = resolve_manifest_loaders(manifest)
        self.assertEqual(loaders["dit"]["loader"], "UnetLoaderGGUFDynamicVRAM")
        self.assertEqual(loaders["dit"]["fallback_loader"], "UnetLoaderGGUF")
        self.assertEqual(resolve_portable_gguf_loader(loaders["dit"]), "UnetLoaderGGUF")
        self.assertTrue(loaders["license"]["opt_in_only"])
        self.assertEqual(loaders["license"]["excluded_territories"], list(MINIMAX_H3_EXCLUDED_TERRITORIES))
        self.assertIn("EU", MINIMAX_H3_LICENSE_DISCLAIMER)
        self.assertEqual(MINIMAX_H3_LICENSE_ID, "MiniMax-H3 Community License")

        portable_loaders = resolve_manifest_loaders(manifest, portable_gguf=True)
        self.assertEqual(portable_loaders["dit"]["loader"], "UnetLoaderGGUF")

        # steps=11 no longer drops to None; steps=12 supports Cold_Zone332 via allow_turbo_at_12=True.
        self.assertEqual(select_turbo_lora_for_steps(loaders, 11)["filename"], "turbo8.safetensors")
        self.assertIsNone(select_turbo_lora_for_steps(loaders, 12))
        self.assertEqual(select_turbo_lora_for_steps(loaders, 12, allow_turbo_at_12=True)["filename"], "turbo8.safetensors")
        self.assertEqual(resolve_h3_turbo_profile(11)["shift_video"], 6.0)
        self.assertEqual(resolve_h3_turbo_profile(11)["shift_audio"], 4.0)

        m_v1 = _sample_manifest()
        m_v1["model_version"] = "v1.0_768p"
        self.assertEqual(resolve_h3_sigma_shifts(m_v1), (6.0, 3.0))
        wf_v1 = build_ref2va_workflow(m_v1, "test", steps=11, portable_gguf=True, extra_loras=(("style.safetensors", 0.5),))
        self.assertEqual(validate_workflow_json(wf_v1), [])
        shift_node = next(n for n in wf_v1.values() if n["class_type"] == "MiniMaxH3SigmaShift")
        self.assertEqual(shift_node["inputs"]["shift_video"], 6.0)
        self.assertIn("UnetLoaderGGUF", {n["class_type"] for n in wf_v1.values()})
        self.assertEqual(sum(1 for n in wf_v1.values() if n["class_type"] == "LoraLoaderModelOnly"), 2)

        # Facade exports preserved.
        for sym in h3_graph.__all__:
            self.assertTrue(hasattr(h3_graph, sym), sym)
        self.assertIs(h3_graph.LatentUpscaleRefineSpec, LatentUpscaleRefineSpec)


class TestTalkingSplitAndAdapters(unittest.TestCase):
    def test_ditto_cuda_fail_fast_infinitetalk_and_facade(self) -> None:
        with self.assertRaises(RuntimeError):
            require_cuda_onnx_providers(["CPUExecutionProvider"])
        self.assertEqual(require_cuda_onnx_providers(["CPUExecutionProvider"], allow_slow_cpu=True), ["CPUExecutionProvider"])
        self.assertEqual(require_cuda_onnx_providers(["CUDAExecutionProvider", "CPUExecutionProvider"])[0], "CUDAExecutionProvider")

        fake_cpu_ort = types.SimpleNamespace(__version__="1.20.0", get_available_providers=lambda: ["CPUExecutionProvider"])
        adapter = DittoTalkingHeadAdapter()
        req = TalkingActingRequest(source_image="hero.png", driving_audio="line.wav")
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_cpu_ort}):
            with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider"):
                adapter.run(req, dry_run=False)
            ok = adapter.run(req, dry_run=False, allow_slow_cpu=True)
            self.assertEqual(ok.metadata["selected_providers"], ["CPUExecutionProvider"])
            self.assertTrue(any("slow CPU" in w for w in ok.warnings))

        contract = DittoPyTorchCudaContract()
        self.assertEqual(contract.license_id, "Apache-2.0")
        self.assertEqual(contract.excluded_substrings, FORBIDDEN_DITTO_MODEL_SUBSTRINGS)
        json.dumps(contract.to_dict(), allow_nan=False)

        wf_it = build_infinitetalk_workflow(
            unet_name="wan21_i2v-Q4_K_M.gguf",
            model_patch_name="infinitetalk.safetensors",
            clip_name="umt5_xxl.safetensors",
            vae_name="wan_vae.safetensors",
            audio_encoder_name="wav2vec2.safetensors",
            prompt="two anime characters talking",
            speaker1_audio="sp1.wav",
            speaker2_audio="sp2.wav",
            speaker1_mask="m1.png",
            speaker2_mask="m2.png",
            start_image="start.png",
            length=80,
        )
        self.assertEqual(validate_workflow_json(wf_it), [])
        it_node = next(n for n in wf_it.values() if n["class_type"] == INFINITETALK_NODE)
        self.assertEqual(it_node["inputs"]["mode"], "two_speakers")
        self.assertEqual(it_node["inputs"]["length"], 81)
        self.assertIn("mode.audio_encoder_output_2", it_node["inputs"])
        self.assertIn("mode.mask_1", it_node["inputs"])
        self.assertIn("mode.mask_2", it_node["inputs"])

        with self.assertRaisesRegex(ValueError, "start_image or previous_frames"):
            build_infinitetalk_workflow(
                unet_name="wan21_i2v-Q4_K_M.gguf",
                model_patch_name="infinitetalk.safetensors",
                clip_name="umt5_xxl.safetensors",
                vae_name="wan_vae.safetensors",
                audio_encoder_name="wav2vec2.safetensors",
                prompt="missing anchors",
                speaker1_audio="sp1.wav",
            )
        wf_it_prev = build_infinitetalk_workflow(
            unet_name="wan21_i2v-Q4_K_M.gguf",
            model_patch_name="infinitetalk.safetensors",
            clip_name="umt5_xxl.safetensors",
            vae_name="wan_vae.safetensors",
            audio_encoder_name="wav2vec2.safetensors",
            prompt="extend with prev frames",
            speaker1_audio="sp1.wav",
            previous_frames="prev.mp4",
        )
        self.assertEqual(validate_workflow_json(wf_it_prev), [])

        it_adapter = InfiniteTalkTalkingActingAdapter()
        res_it = it_adapter.run(
            TalkingActingRequest(
                source_image="start.png",
                driving_audio="sp1.wav",
                prompt="anime dialogue",
                ref_audios=("sp1.wav", "sp2.wav"),
                metadata={"speaker1_mask": "m1.png", "speaker2_mask": "m2.png"},
            )
        )
        self.assertEqual(res_it.license_id, "Apache-2.0")
        self.assertEqual(res_it.metadata["mode"], "two_speakers")
        json.dumps(res_it.to_dict(), allow_nan=False)

        self.assertIsInstance(talking_acting_adapter.select_talking_acting_backend("infinitetalk", apache_only=True), InfiniteTalkTalkingActingAdapter)
        self.assertIsInstance(talking_acting_adapter.KuchipakuFallbackAdapter(), KuchipakuFallbackAdapter)
        for sym in talking_acting_adapter.__all__:
            self.assertTrue(hasattr(talking_acting_adapter, sym), sym)

        h3_res = talking_acting_adapter.MiniMaxH3Ref2VAAdapter(manifest=_sample_manifest()).run(req, dry_run=True)
        self.assertTrue(any("EU, UK, KR, and US" in w for w in h3_res.warnings))


class TestPhase0HygieneAndLocLimits(unittest.TestCase):
    def test_loc_encoding_paths_imports_and_allow_nan(self) -> None:
        win_home_re = re.compile(r"[A-Za-z]:\\Users\\")
        posix_home_re = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")
        for rel, max_loc in _PHASE0_FILES:
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), rel)
            self.assertNotIn(b"\r", raw, rel)
            text = raw.decode("utf-8")
            loc = len(text.splitlines())
            self.assertLessEqual(loc, max_loc, f"{rel}: {loc} > {max_loc}")
            self.assertNotIn(_FORBIDDEN_TOKEN, text.lower(), rel)
            self.assertIsNone(win_home_re.search(text), rel)
            self.assertIsNone(posix_home_re.search(text), rel)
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
                    self.assertTrue(guarded, f"{rel}:{node.lineno}")

    def test_clean_subprocess_lazy_imports(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.runtime.h3, koma_h3.runtime.prefix_stream_graph, "
            "koma_h3.runtime.pi_h3_graph, koma_h3.runtime.talking_acting_adapter; "
            "banned = {'torch','scipy','cv2','PIL','onnxruntime','diffusers','transformers','voxcpm','qwen_tts','soundfile'}; "
            "bad = sorted(m for m in banned if m in sys.modules); "
            "assert not bad, bad; print('V2_P0_GRAPHS_TALK_CLEAN_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("V2_P0_GRAPHS_TALK_CLEAN_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
