"""Phase 3 verification tests for video_probe and style_lora_recipe splits (Apache-2.0)."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.models import _lora_dataset_audit, _lora_recipe, _lora_specs, _lora_turnaround_audit
from koma_h3.reverse import (
    _probe_blueprint,
    _probe_cli,
    _probe_commands,
    _probe_common,
    _probe_evidence,
    _probe_parsers,
    _probe_render,
)

_HEAVY_TOP_LEVEL = frozenset({"torch", "scipy", "cv2", "PIL", "onnxruntime", "diffusers", "transformers"})
_VS_TOK = "video" + "_" + "studio"
_HOME_RE = re.compile(
    r"(?:[A-Za-z]:\\+" + "Users" + r"\\+[A-Za-z0-9_.\-]|"
    + "file" + ":///|/" + "home" + r"/[A-Za-z0-9_.\-]|/" + "Users" + r"/[A-Za-z0-9_.\-])"
)
_EXPECTED_VIDEO_PROBE_ALL = [
    "VISUAL_TAXONOMY_11",
    "AI_EDIT_KINDS_7",
    "TRANSITION_KINDS_10",
    "EVIDENCE_CONFIDENCE_TIERS",
    "LICENSE_GUARD_TAG",
    "sanitize_source_label",
    "parse_ffprobe_json",
    "parse_volumedetect_silencedetect",
    "parse_scene_cuts",
    "detect_24_to_30_cadence",
    "render_video_md_scaffold",
    "render_layered_video_md_bundle",
    "export_video_md_blueprint",
    "build_storyboard_grid_cmd",
    "build_shot_triptych_cmd",
    "build_dense_tiles_cmd",
    "build_whitelist_scrub_cmd",
    "scan_media_bytes_for_hidden_metadata",
    "evaluate_provenance_evidence",
    "extract_structural_priors",
    "main",
]
_EXPECTED_LORA_ALL = [
    "SUPPORTED_IMAGE_EXTS",
    "SUPPORTED_CAPTION_EXTS",
    "SKIP_DIRS",
    "SUPPORTED_FAMILIES",
    "SUPPORTED_TRAINERS",
    "GENERIC_TRIGGER_TOKENS",
    "FORBIDDEN_AI_PLASTIC_TERMS",
    "TRIGGER_TOKEN_RE",
    "LOCAL_PATH_RE",
    "CN_PHONE_RE",
    "FAMILY_SPECS",
    "REQUIRED_TURNAROUND_VIEWS",
    "audit_style_dataset",
    "compile_lora_training_recipe",
    "audit_turnaround_sheet_set",
]


def _owned_module_paths() -> tuple[list[Path], list[Path]]:
    probe_mods = sorted((REPO_ROOT / "koma_h3" / "reverse").glob("_probe_*.py"))
    lora_mods = sorted((REPO_ROOT / "koma_h3" / "models").glob("_lora_*.py"))
    return probe_mods, lora_mods


class TestPhase3ProbeAndLoraSplit(unittest.TestCase):
    def test_facade_export_parity(self) -> None:
        probe_mods = (_probe_blueprint, _probe_cli, _probe_commands, _probe_common, _probe_evidence, _probe_parsers, _probe_render)
        for name in _EXPECTED_VIDEO_PROBE_ALL:
            self.assertTrue(any(hasattr(m, name) for m in probe_mods), f"Missing probe symbol {name}")

        lora_mods = (_lora_dataset_audit, _lora_recipe, _lora_specs, _lora_turnaround_audit)
        for name in _EXPECTED_LORA_ALL:
            self.assertTrue(any(hasattr(m, name) for m in lora_mods), f"Missing lora symbol {name}")

    def test_loc_budgets_for_facades_and_atomic_modules(self) -> None:
        probe_mods, lora_mods = _owned_module_paths()
        self.assertGreaterEqual(len(probe_mods), 5)
        self.assertGreaterEqual(len(lora_mods), 3)

        for path in probe_mods + lora_mods:
            loc = len(path.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(loc, 480, f"Module {path.name} exceeded 480 LOC: {loc}")

    def test_encoding_hygiene_ast_and_no_heavy_top_level_imports(self) -> None:
        probe_mods, lora_mods = _owned_module_paths()
        targets = probe_mods + lora_mods + [
            Path(__file__).resolve(),
        ]
        for path in targets:
            raw = path.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {path.name}")
            self.assertNotIn(b"\r", raw, f"CR in {path.name}")
            text = raw.decode("utf-8")
            tree = ast.parse(text, filename=path.name)
            re_lines: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "compile":
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "re":
                        re_lines.update(range(node.lineno, getattr(node, "end_lineno", node.lineno) + 1))

            if path != Path(__file__).resolve():
                for ln_no, line in enumerate(text.splitlines(), 1):
                    self.assertNotIn(_VS_TOK, line.lower(), f"Forbidden token in {path.name}:{ln_no}")
                    if ln_no not in re_lines:
                        self.assertIsNone(_HOME_RE.search(line), f"Local path in {path.name}:{ln_no}")

            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], _HEAVY_TOP_LEVEL, path.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], _HEAVY_TOP_LEVEL, path.name)

            if path == Path(__file__).resolve():
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("dump", "dumps")
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "json"
                ):
                    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                    self.assertIn("allow_nan", kw, f"Missing allow_nan=False in {path.name}:{node.lineno}")
                    self.assertIsInstance(kw["allow_nan"], ast.Constant)
                    self.assertFalse(kw["allow_nan"].value, f"allow_nan must be False in {path.name}:{node.lineno}")
                elif isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    exc = node.type
                    is_broad = exc is None or (isinstance(exc, ast.Name) and exc.id == "Exception")
                    if isinstance(exc, ast.Tuple):
                        is_broad = any(isinstance(e, ast.Name) and e.id == "Exception" for e in exc.elts)
                    self.assertFalse(is_broad, f"Silent broad except pass in {path.name}:{node.lineno}")

    def test_fresh_subprocess_import_is_lazy(self) -> None:
        heavy = sorted(_HEAVY_TOP_LEVEL)
        script = "\n".join([
            "import json, sys",
            f"sys.path.insert(0, {str(REPO_ROOT)!r})",
            "import koma_h3.reverse._probe_commands",
            "import koma_h3.models._lora_recipe",
            f"leaked = [m for m in {heavy!r} if m in sys.modules]",
            "print(json.dumps(leaked, allow_nan=False))",
        ])
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", script],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertEqual(proc.stdout.strip(), "[]")

    def test_cli_command_helpers_reuse_builders(self) -> None:
        captured: list[list[str]] = []
        orig_run = _probe_cli._run_cmd
        try:
            _probe_cli._run_cmd = lambda cmd: (captured.append(list(cmd)) or (0, "", ""))  # type: ignore[assignment]
            _probe_cli._render_storyboard_cli("custom_ffmpeg", "clip.mp4", 6.0, "board.jpg", max_frames=12)
            _probe_cli._render_dense_tiles_cli("custom_ffmpeg", "clip.mp4", 1.0, 2.0, 0.2, "tiles.jpg")
        finally:
            _probe_cli._run_cmd = orig_run

        expected_board = _probe_commands.build_storyboard_grid_cmd("clip.mp4", "board.jpg", 6.0, max_frames=12)
        expected_board[0] = "custom_ffmpeg"
        expected_tiles = _probe_commands.build_dense_tiles_cmd("clip.mp4", 1.0, 2.0, "tiles.jpg", every_s=0.2)
        expected_tiles[0] = "custom_ffmpeg"
        self.assertEqual(captured, [expected_board, expected_tiles])


if __name__ == "__main__":
    unittest.main()
