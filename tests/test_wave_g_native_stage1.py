"""Wave G (v0.4.4) Stage 1 tests: native diffusers keyframe executor + optics threshold.

Pure CPU, zero network, zero torch/diffusers/PIL/onnxruntime required.
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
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

from koma_h3.contracts import (
    CameraOpticsSpec,
    KeyframeExecutorProtocol,
    StageExecutionReport,
)
from koma_h3.critic.critic_gates import audit_camera_optics_parallax
from koma_h3.runtime import NativeDiffusersKeyframeExecutor, NativeFilmEngine
from koma_h3.runtime.native_vram_stage import ExternalServiceForbiddenError
from koma_h3.wish_brain.shot_director import (
    compile_optics_prompt_clause,
    compile_reference_sheet_guard,
)

_BANNED_TOP_LEVEL = frozenset({"torch", "diffusers", "transformers", "PIL", "cv2", "onnxruntime"})

_STAGE1_FILES: tuple[str, ...] = (
    "koma_h3/critic/critic_gates.py",
    "koma_h3/runtime/native_keyframe.py",
    "koma_h3/runtime/native_engine.py",
    "koma_h3/runtime/__init__.py",
    "tests/test_wave_g_native_stage1.py",
)

_BANNED_SLOP_WORDS: tuple[str, ...] = (
    "seamlessly",
    "revolutionary",
    "unleash",
    "cutting-edge",
    "game-changer",
    "effortlessly",
    "synergy",
    "holistic",
    "next-generation",
    "supercharge",
    "bespoke",
    "tapestry",
    "groundbreaking",
    "transformative",
    "magical",
    "world-class",
    "state-of-the-art",
    "turnkey",
)


def _make_stub_ir(
    *,
    subtitle: str = "SECRET_SUBTITLE_LINE_999",
    include_optics: bool = True,
) -> types.SimpleNamespace:
    block0 = types.SimpleNamespace(
        block_id="blk_01",
        index=0,
        role="interrupt_hook",
        duration_s=4.0,
        frame_count=97,
        fps=24,
        camera_framing="MCU",
        focal_length_mm=35,
        speaker_id="char_a",
        emotion="neutral",
        dialogue_zh=subtitle,
        negative_prompt_safe="blurry hands, extra fingers",
        transition_out="hard_cut",
    )
    shot0: dict[str, object] = {
        "block_index": 0,
        "shot_scale": "MCU",
        "focal_mm": 35,
        "staging": {
            "foreground_occluder": "dark timber eave",
            "midground_action": f"character holds teacup beside window {subtitle}",
            "background_story_payoff": "distant tiled rooftops at dusk",
        },
        "color_script": {
            "palette_name": "woodblock_dusk_amber",
            "dominant_hex": "#D29D54",
            "accent_hex": "#B53E2A",
            "shadow_hex": "#26282A",
            "key_temp_k": 3900,
        },
    }
    if include_optics:
        shot0["camera_optics"] = CameraOpticsSpec(
            focal_length_mm=35.0,
            subject_distance_m=1.2,
            framing="MCU",
            camera_movement="dolly_in",
        ).to_dict()
    return types.SimpleNamespace(
        width=832,
        height=480,
        target_width=1280,
        target_height=720,
        steps=8,
        physical_concept=f"tea steams in late sun {subtitle}",
        blocks=(block0,),
        color_script=(shot0,),
        story_script={"active_props": ["ceramic teacup"]},
    )


class TestResolutionRelativeOpticsThreshold(unittest.TestCase):
    def _dummy_scene(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        frames = np.zeros((2, h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=bool)
        mask[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = True
        return frames, mask

    def test_1600px_subpixel_shift_passes_default(self) -> None:
        frames, mask = self._dummy_scene(900, 1600)
        zoom = CameraOpticsSpec(camera_movement="zoom_in")
        factor = math.ceil(1600 / 192.0)  # 9
        fits = [
            {"scale": 1.04, "dx": 1.3301 / factor, "dy": 0.0, "ok": True},
            {"scale": 1.04, "dx": 0.0, "dy": 0.0, "ok": True},
        ]
        with mock.patch("koma_h3.critic.critic_gates._optics_masked_fit", side_effect=fits):
            res = audit_camera_optics_parallax(frames, mask, zoom)
        self.assertTrue(res["measurement_ok"])
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["defect_code"], "")
        self.assertEqual(res["effective_max_zoom_differential_px"], 3.2)
        self.assertAlmostEqual(res["differential_px"], 1.3301, places=3)
        json.dumps(res, allow_nan=False)

    def test_1600px_large_warp_fails(self) -> None:
        frames, mask = self._dummy_scene(900, 1600)
        zoom = CameraOpticsSpec(camera_movement="zoom_in")
        factor = math.ceil(1600 / 192.0)  # 9
        fits = [
            {"scale": 1.06, "dx": 4.5 / factor, "dy": 0.0, "ok": True},
            {"scale": 1.04, "dx": 0.0, "dy": 0.0, "ok": True},
        ]
        with mock.patch("koma_h3.critic.critic_gates._optics_masked_fit", side_effect=fits):
            res = audit_camera_optics_parallax(frames, mask, zoom)
        self.assertFalse(res["passed"])
        self.assertEqual(res["defect_code"], "DEFECT_ZOOM_PERSPECTIVE_WARP")
        self.assertEqual(res["effective_max_zoom_differential_px"], 3.2)
        self.assertGreater(res["differential_px"], 3.2)

    def test_small_frame_keeps_1_2px_floor(self) -> None:
        for h, w in ((240, 320), (400, 600)):
            frames, mask = self._dummy_scene(h, w)
            zoom = CameraOpticsSpec(camera_movement="zoom_in")
            factor = math.ceil(max(h, w) / 192.0)
            fits = [
                {"scale": 1.0, "dx": 1.33 / factor, "dy": 0.0, "ok": True},
                {"scale": 1.0, "dx": 0.0, "dy": 0.0, "ok": True},
            ]
            with mock.patch("koma_h3.critic.critic_gates._optics_masked_fit", side_effect=fits):
                res = audit_camera_optics_parallax(frames, mask, zoom)
            self.assertEqual(res["effective_max_zoom_differential_px"], 1.2)
            self.assertFalse(res["passed"])
            self.assertEqual(res["defect_code"], "DEFECT_ZOOM_PERSPECTIVE_WARP")

    def test_explicit_override_honored_verbatim(self) -> None:
        frames, mask = self._dummy_scene(900, 1600)
        zoom = CameraOpticsSpec(camera_movement="zoom_in")
        factor = math.ceil(1600 / 192.0)  # 9
        fits_fail = [
            {"scale": 1.0, "dx": 1.3301 / factor, "dy": 0.0, "ok": True},
            {"scale": 1.0, "dx": 0.0, "dy": 0.0, "ok": True},
        ]
        with mock.patch("koma_h3.critic.critic_gates._optics_masked_fit", side_effect=fits_fail):
            strict = audit_camera_optics_parallax(frames, mask, zoom, max_zoom_differential_px=1.0)
        self.assertEqual(strict["effective_max_zoom_differential_px"], 1.0)
        self.assertFalse(strict["passed"])
        self.assertEqual(strict["defect_code"], "DEFECT_ZOOM_PERSPECTIVE_WARP")

        fits_pass = [
            {"scale": 1.0, "dx": 4.0 / factor, "dy": 0.0, "ok": True},
            {"scale": 1.0, "dx": 0.0, "dy": 0.0, "ok": True},
        ]
        with mock.patch("koma_h3.critic.critic_gates._optics_masked_fit", side_effect=fits_pass):
            relaxed = audit_camera_optics_parallax(frames, mask, zoom, max_zoom_differential_px=5.0)
        self.assertEqual(relaxed["effective_max_zoom_differential_px"], 5.0)
        self.assertTrue(relaxed["passed"])


class TestNativeDiffusersKeyframeExecutor(unittest.TestCase):
    def test_protocol_and_no_heavy_imports(self) -> None:
        ex = NativeDiffusersKeyframeExecutor()
        self.assertIsInstance(ex, KeyframeExecutorProtocol)
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "from koma_h3.runtime import NativeDiffusersKeyframeExecutor, NativeFilmEngine; "
            "ex = NativeDiffusersKeyframeExecutor(); "
            "bad = [m for m in ('torch', 'diffusers', 'transformers', 'PIL', 'cv2', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, bad; print('STAGE1_LIGHT_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("STAGE1_LIGHT_OK", proc.stdout)

    def test_prompt_compilation_includes_directives_and_excludes_subtitles(self) -> None:
        subtitle = "SECRET_SUBTITLE_LINE_999"
        ir_opt = _make_stub_ir(subtitle=subtitle, include_optics=True)
        ex = NativeDiffusersKeyframeExecutor()
        prompt = ex.build_keyframe_prompt(ir_opt)
        self.assertIn("woodblock_dusk_amber", prompt)
        self.assertIn("#D29D54", prompt)
        raw_opt = {
            k: v
            for k, v in ir_opt.color_script[0]["camera_optics"].items()
            if k not in ("horizontal_fov_deg", "parallax_expected")
        }
        self.assertIn(
            compile_optics_prompt_clause(CameraOpticsSpec(**raw_opt)),
            prompt,
        )
        self.assertIn(compile_reference_sheet_guard(preserve_headroom=True), prompt)
        self.assertNotIn(subtitle, prompt)
        self.assertIn("No subtitles", prompt)

        ir_plain = _make_stub_ir(subtitle=subtitle, include_optics=False)
        plain_prompt = ex.build_keyframe_prompt(ir_plain)
        self.assertIn("MCU framing", plain_prompt)
        self.assertIn("35mm lens", plain_prompt)
        self.assertNotIn(subtitle, plain_prompt)

    def test_discover_local_models_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "NetaYume-Lumina-Q4_K_M.gguf").write_bytes(b"\x00")
            (d / "Z-Image-Turbo.safetensors").write_bytes(b"\x00")
            (d / "sdxl_anime.safetensors").write_bytes(b"\x00")
            (d / "unrelated_audio.safetensors").write_bytes(b"\x00")
            calls: list[tuple[str, bool]] = []

            def _fake_snap(repo_id: str, *, local_files_only: bool = False) -> str:
                calls.append((repo_id, local_files_only))
                if "NetaYume" in repo_id:
                    return str(d / "hf_netayume")
                raise FileNotFoundError("not cached")

            fake_hf = types.SimpleNamespace(snapshot_download=_fake_snap)
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                found = NativeDiffusersKeyframeExecutor().discover_local_keyframe_models(search_dirs=[d])

        self.assertTrue(calls)
        self.assertTrue(all(flag is True for _, flag in calls))
        names = {Path(item["path"]).name for item in found}
        self.assertEqual(
            names,
            {"hf_netayume", "NetaYume-Lumina-Q4_K_M.gguf", "Z-Image-Turbo.safetensors", "sdxl_anime.safetensors"},
        )
        json.dumps(found, allow_nan=False)

    def test_dry_run_plan_only_and_external_url_blocked(self) -> None:
        ir = _make_stub_ir()
        ex = NativeDiffusersKeyframeExecutor()
        with mock.patch.object(ex, "discover_local_keyframe_models", return_value=[]):
            rep = ex.execute_keyframe(ir, dry_run=True)
        self.assertIsInstance(rep, StageExecutionReport)
        self.assertEqual(rep.stage_id, "stage_1_keyframe")
        self.assertEqual(rep.status, "plan_only")
        self.assertEqual(rep.backend_id, "native_diffusers_keyframe")
        self.assertEqual(rep.metrics["pixels_rendered"], 0)
        self.assertTrue(rep.metrics["zero_http_daemons"])
        self.assertIn("compiled_prompt", rep.artifacts)
        self.assertIn("keyframe_plan", rep.artifacts)
        self.assertIn("discovered_models", rep.artifacts)
        self.assertEqual(rep.error, "")
        json.dumps(rep.to_dict(), allow_nan=False)

        with self.assertRaises(ExternalServiceForbiddenError):
            ex.execute_keyframe(ir, model_path="http://127.0.0.1:8188/model.safetensors")

    def test_execute_non_dry_run_missing_dependency_or_model_blocked(self) -> None:
        ir = _make_stub_ir()
        ex = NativeDiffusersKeyframeExecutor()
        with (
            mock.patch.object(ex, "discover_local_keyframe_models", return_value=[]),
            mock.patch("koma_h3.runtime._keyframe_executor._module_available", return_value=False),
        ):
            dep_rep = ex.execute_keyframe(ir, dry_run=False)
        self.assertEqual(dep_rep.status, "blocked_dependency")
        self.assertIn("missing_dependency", dep_rep.error)

        with (
            mock.patch.object(ex, "discover_local_keyframe_models", return_value=[]),
            mock.patch("koma_h3.runtime._keyframe_executor._module_available", return_value=True),
        ):
            mod_rep = ex.execute_keyframe(ir, dry_run=False)
        self.assertEqual(mod_rep.status, "blocked_dependency")
        self.assertEqual(mod_rep.error, "no_local_keyframe_model_found")

    def test_execute_non_dry_run_mock_factory_renders_in_process(self) -> None:
        events: list[str] = []

        class _FakeImage:
            def save(self, path: str) -> None:
                Path(path).write_bytes(b"PNG_STUB")
                events.append("saved")

        class _FakeVAE:
            def enable_tiling(self) -> None:
                events.append("tiling")

        class _FakePipe:
            vae = _FakeVAE()

            def enable_model_cpu_offload(self) -> None:
                events.append("cpu_offload")

            def __call__(self, **kwargs: object) -> types.SimpleNamespace:
                events.append(f"call:{kwargs['width']}x{kwargs['height']}:{kwargs['num_inference_steps']}")
                return types.SimpleNamespace(images=[_FakeImage()])

        def _factory(*, model_path: str, family: str, local_files_only: bool) -> _FakePipe:
            self.assertTrue(local_files_only)
            self.assertEqual(family, "lumina2")
            self.assertIn("NetaYume", model_path)
            return _FakePipe()

        ir = _make_stub_ir()
        ex = NativeDiffusersKeyframeExecutor(_pipeline_factory=_factory)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            model_file = Path(td) / "NetaYume-Lumina-Image-2.0.safetensors"
            model_file.write_bytes(b"\x00")
            with mock.patch.object(ex, "discover_local_keyframe_models", return_value=[]):
                rep = ex.execute_keyframe(
                    ir,
                    out_dir=out_dir,
                    dry_run=False,
                    model_path=model_file,
                    width=512,
                    height=320,
                    steps=4,
                    seed=7,
                )
            self.assertEqual(rep.status, "executed_in_process")
            self.assertEqual(rep.backend_id, "native_diffusers_keyframe")
            self.assertEqual(rep.error, "")
            self.assertEqual(rep.metrics["width"], 512)
            self.assertEqual(rep.metrics["height"], 320)
            self.assertEqual(rep.metrics["pixels_rendered"], 512 * 320)
            self.assertEqual(rep.metrics["torch_peak_alloc_mib"], 0.0)
            self.assertTrue(rep.metrics["zero_http_daemons"])
            out_file = Path(rep.artifacts["output_path"])
            self.assertEqual(out_file.name, "keyframe_s01.png")
            self.assertTrue(out_file.is_file())
            self.assertEqual(out_file.read_bytes(), b"PNG_STUB")
            self.assertEqual(events, ["cpu_offload", "tiling", "call:512x320:4", "saved"])
            json.dumps(rep.to_dict(), allow_nan=False)

    def test_native_film_engine_default_stays_plan_only_and_opt_in_switches(self) -> None:
        default_engine = NativeFilmEngine()
        self.assertEqual(type(default_engine._keyframe_executor).__name__, "PlanOnlyKeyframeExecutor")
        opt_in_engine = NativeFilmEngine(enable_native_keyframe=True)
        self.assertIsInstance(opt_in_engine._keyframe_executor, NativeDiffusersKeyframeExecutor)


class TestWaveGStage1Hygiene(unittest.TestCase):
    def test_ast_imports_json_guard_and_utf8_lf(self) -> None:
        for rel in _STAGE1_FILES:
            path = REPO_ROOT / rel
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CR in {rel}")
            tree = ast.parse(raw.decode("utf-8"), filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or "").split(".")[0], _BANNED_TOP_LEVEL, f"{rel}: {node.module}")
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
                    self.assertTrue(guarded, f"{rel}:{node.lineno} json.{node.func.attr} lacks allow_nan=False")

    def test_native_keyframe_has_no_http_tokens(self) -> None:
        text = (REPO_ROOT / "koma_h3/runtime/native_keyframe.py").read_text(encoding="utf-8")
        for token in ("urllib", "requests", "http.client", "socket", "8188"):
            self.assertNotIn(token, text, token)

    def test_roadmap_hygiene(self) -> None:
        raw = (REPO_ROOT / "ROADMAP.md").read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        text = raw.decode("utf-8")
        low = text.lower()
        for ver in ("v0.4.4", "v0.5.0", "v0.6.0"):
            self.assertIn(ver, text)
        for bad in _BANNED_SLOP_WORDS:
            self.assertNotIn(bad, low, f"banned word in ROADMAP.md: {bad}")


if __name__ == "__main__":
    unittest.main()
