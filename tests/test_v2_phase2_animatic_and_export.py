# SPDX-License-Identifier: Apache-2.0
"""Phase 2 tests: audio-first sub-shots, Stage-1.5 animatic gate, NLE export & CLI."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.audio_acting.audio_common import MASTER_SAMPLE_RATE_HZ, read_wav_mono_float, write_pcm16_wav
from koma_h3.core.paths import find_ffmpeg
from koma_h3.export import (
    build_hyperframes_manifest,
    export_fcp7_xml,
    export_nle_bundle,
    export_otio_json,
    export_review_receipt_html,
    export_srt_captions,
    verify_srt_drift_ms,
)
from koma_h3.harness.animatic_gate import (
    evaluate_style_frame_gate,
    render_overhead_180_axis_svg,
    run_stage15_animatic_gate,
)
from koma_h3.ir.shot_graph_schema import validate_shot_graph
from koma_h3.timing.subshot_composer import (
    DialogueTurnSpec,
    assign_koma_uchi,
    build_unified_shot_dialogue_guide,
    compose_audio_first_subshots,
    compute_pacing_cv,
)


def _clean_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 token rejected: {token}")


def _tone(freq_hz: float, dur_s: float, sr: int = 24000, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr)), dtype=np.float64) / float(sr)
    return amp * np.sin(2.0 * math.pi * freq_hz * t)


def _click_track(bpm: float = 120.0, dur_s: float = 10.0, sr: int = 24000) -> np.ndarray:
    n = int(round(dur_s * sr))
    sig = np.zeros(n, dtype=np.float64)
    period = 60.0 / bpm
    ct = np.arange(int(0.02 * sr), dtype=np.float64) / float(sr)
    kick = 0.8 * np.sin(2.0 * math.pi * 110.0 * ct) * np.exp(-ct * 70.0)
    k = 0
    while k * period < dur_s - 0.05:
        pos = int(round(k * period * sr))
        end = min(n, pos + kick.size)
        sig[pos:end] += kick[: end - pos]
        k += 1
    return sig


class TestSubShotComposerAndAudioGuide(unittest.TestCase):
    def test_non_uniform_pacing_zero_clipping_and_ma_breathing(self) -> None:
        turns = [
            DialogueTurnSpec("t1", "akira", "先看这里。", voice_mode="on_screen", wav_duration_s=1.75, role="dialogue"),
            DialogueTurnSpec("t2", "ren", "雨停了。", voice_mode="on_screen", wav_duration_s=1.75, role="dialogue"),
            DialogueTurnSpec("t3", "akira", "别回头听。", voice_mode="O.S.", wav_duration_s=1.75, role="dialogue", offscreen_breathing=True),
            DialogueTurnSpec("t4", "ren", "门还开着。", voice_mode="on_screen", wav_duration_s=1.75, role="closeout_anchor"),
        ]
        tl = compose_audio_first_subshots(turns, title="NonUniform Test", timeline_id="tl_nu", fps=24, bpm=120.0)
        self.assertGreaterEqual(tl.pacing_cv, 0.22, f"Flat metronome detected: CV={tl.pacing_cv}")
        self.assertEqual(tl.clipped_turns_count, 0)
        self.assertGreaterEqual(tl.ma_gap_count, 1)
        self.assertGreaterEqual(tl.min_offscreen_ma_s, 0.5)
        self.assertEqual(tl.visible_mouth_desync_count, 0)
        self.assertTrue(validate_shot_graph(tl.shot_graph)["valid"])
        for ss in tl.subshots:
            if ss.kind == "clip":
                self.assertGreaterEqual(ss.duration_s + 1e-6, ss.utterance_duration_s)
            else:
                self.assertEqual(ss.koma_uchi, "tome")
        json.dumps(tl.to_dict(), allow_nan=False)

    def test_koma_uchi_modes_and_downbeat_tracker_hook(self) -> None:
        self.assertEqual(assign_koma_uchi("climax"), "on-1s")
        self.assertEqual(assign_koma_uchi("dialogue"), "on-2s")
        self.assertEqual(assign_koma_uchi("reaction"), "on-3s")
        self.assertEqual(assign_koma_uchi("ma_hold"), "tome")
        self.assertEqual(assign_koma_uchi("dialogue", planned_hold_s=0.6), "tome")
        self.assertEqual(compute_pacing_cv([1.75, 1.75, 1.75, 1.75]), 0.0)

        clicks = _click_track(120.0, dur_s=8.0, sr=24000)
        turns = [
            DialogueTurnSpec("b1", "a", "第一句。", wav_duration_s=1.2, role="climax"),
            DialogueTurnSpec("b2", "b", "", voice_mode="O.S.", role="reaction"),
            DialogueTurnSpec("b3", "a", "第三句来了。", wav_duration_s=2.4, role="dialogue"),
        ]
        tl = compose_audio_first_subshots(turns, fps=24, music_samples=clicks, music_sample_rate=24000)
        self.assertIsNotNone(tl.bpm)
        self.assertGreater(len(tl.downbeats_s), 0)
        self.assertEqual(tl.clipped_turns_count, 0)
        self.assertGreaterEqual(tl.pacing_cv, 0.22)
        self.assertEqual({s.koma_uchi for s in tl.subshots if s.kind == "clip"}, {"on-1s", "on-2s", "on-3s"})

    def test_jl_cut_safety_never_desyncs_visible_mouths(self) -> None:
        turns = [
            DialogueTurnSpec("s1", "akira", "", voice_mode="O.S.", role="reaction"),
            DialogueTurnSpec("s2", "akira", "画外声音先行。", voice_mode="O.S.", wav_duration_s=1.4, allow_j_cut=True, allow_l_cut=True),
            DialogueTurnSpec("s3", "ren", "", voice_mode="O.S.", role="reaction"),
            DialogueTurnSpec("s4", "ren", "当面说话不许错位。", voice_mode="on_screen", wav_duration_s=1.9, allow_j_cut=True, allow_l_cut=True),
            DialogueTurnSpec("s5", "akira", "", voice_mode="O.S.", role="reaction"),
        ]
        tl = compose_audio_first_subshots(turns, fps=24)
        self.assertEqual(tl.visible_mouth_desync_count, 0)
        by_id = {s.subshot_id: s for s in tl.subshots}
        # O.S. turn surrounded by silent reactions allows safe J/L cut.
        self.assertTrue(by_id["s2"].av_decoupled)
        self.assertGreater(by_id["s2"].audio_lead_s, 0.0)
        # Visible on_screen speaking mouth MUST stay hard_cut with zero lead/lag.
        self.assertFalse(by_id["s4"].av_decoupled)
        self.assertEqual(by_id["s4"].audio_lead_s, 0.0)
        self.assertEqual(by_id["s4"].audio_lag_s, 0.0)
        self.assertEqual(by_id["s4"].cut_type, "hard_cut")

    def test_unified_dialogue_guide_wav_stitching_48k(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_guide_") as tmp:
            td = Path(tmp)
            w1 = write_pcm16_wav(td / "spk1.wav", _tone(440.0, 0.8, sr=24000, amp=0.3), sample_rate_hz=24000)
            w2 = write_pcm16_wav(td / "spk2.wav", _tone(660.0, 0.9, sr=48000, amp=0.35), sample_rate_hz=48000)
            turns = [
                DialogueTurnSpec("u1", "akira", "你好。", voice_mode="on_screen", wav_path=str(w1)),
                DialogueTurnSpec("u2", "ren", "晚安。", voice_mode="O.S.", wav_path=str(w2), offscreen_breathing=True),
            ]
            tl = compose_audio_first_subshots(turns, fps=24)
            out_wav = td / "unified_guide.wav"
            guide = build_unified_shot_dialogue_guide(tl.subshots, shot_duration_s=tl.total_duration_s, out_wav_path=out_wav)
            self.assertEqual(guide["single_guide_rule"], "unified_full_shot_multi_speaker_guide")
            self.assertEqual(guide["sample_rate_hz"], MASTER_SAMPLE_RATE_HZ)
            self.assertEqual(guide["speakers"], ["akira", "ren"])
            self.assertTrue(out_wav.is_file())
            self.assertEqual(len(guide["wav_sha256"]), 64)
            arr, sr = read_wav_mono_float(out_wav)
            self.assertEqual(sr, 48000)
            self.assertEqual(arr.size, int(round(tl.total_duration_s * 48000)))
            self.assertGreater(float(np.max(np.abs(arr))), 0.1)
            self.assertLessEqual(float(np.max(np.abs(arr))), 0.999)
            self.assertTrue(all(not seg["clipped"] for seg in guide["segments"]))
            json.dumps(guide, allow_nan=False)


class TestAnimaticGateAndSvgAxisMap(unittest.TestCase):
    def test_svg_180_axis_map_flags_crossings_and_respects_bridge(self) -> None:
        ok_shots = [
            {"subshot_id": "s1", "eyeline_axis": "left_to_right_180", "framing": "MCU", "duration_s": 1.6},
            {"subshot_id": "s2", "eyeline_axis": "left_to_right_180", "framing": "CU", "duration_s": 2.2},
        ]
        svg_ok, rep_ok = render_overhead_180_axis_svg(ok_shots)
        ET.fromstring(svg_ok)
        self.assertTrue(rep_ok["valid"])
        self.assertEqual(rep_ok["crossing_count"], 0)
        self.assertNotIn("AXIS CROSSING", svg_ok)

        bad_shots = [
            {"subshot_id": "s1", "eyeline_axis": "left_to_right_180", "framing": "MCU", "duration_s": 1.6},
            {"subshot_id": "s2", "eyeline_axis": "right_to_left_180", "framing": "CU", "duration_s": 2.2},
        ]
        svg_bad, rep_bad = render_overhead_180_axis_svg(bad_shots)
        ET.fromstring(svg_bad)
        self.assertFalse(rep_bad["valid"])
        self.assertEqual(rep_bad["crossing_count"], 1)
        self.assertIn("AXIS CROSSING", svg_bad)

        bridge_shots = [
            {"subshot_id": "s1", "eyeline_axis": "left_to_right_180", "framing": "MCU", "duration_s": 1.6},
            {"subshot_id": "s2", "eyeline_axis": "right_to_left_180", "framing": "WS", "duration_s": 2.5},
        ]
        _, rep_bridge = render_overhead_180_axis_svg(bridge_shots)
        self.assertTrue(rep_bridge["valid"])

    def test_stage15_animatic_gate_fallbacks_style_gate_and_budget(self) -> None:
        turns = [
            DialogueTurnSpec(f"s{i+1}", "akira" if i % 2 == 0 else "ren", f"第{i+1}句台词。", wav_duration_s=2.0 + (0.9 if i % 2 else 0.0), role=("climax" if i == 4 else "dialogue"), eyeline_axis=("right_to_left_180" if i == 3 else "left_to_right_180"))
            for i in range(6)
        ]
        tl = compose_audio_first_subshots(turns, title="Six Shot Wish", timeline_id="tl_6s", fps=24)
        with tempfile.TemporaryDirectory(prefix="koma_anim_") as tmp:
            td = Path(tmp)
            # 1) dry_run manifest fallback
            r_dry = run_stage15_animatic_gate(tl, out_dir=td / "dry", dry_run=True)
            self.assertEqual(r_dry["mode"], "manifest_fallback")
            self.assertEqual(r_dry["fallback_reason"], "dry_run")
            self.assertFalse(r_dry["video_rendered"])
            self.assertTrue(r_dry["within_10s_target"])
            self.assertFalse(r_dry["axis_valid"])
            self.assertTrue(Path(r_dry["svg_map_path"]).is_file())
            self.assertTrue(Path(r_dry["manifest_path"]).is_file())
            json.dumps(r_dry, allow_nan=False)

            # 2) ffmpeg absent graceful fallback
            with mock.patch("koma_h3.harness.animatic_gate.find_ffmpeg", return_value=None):
                r_noff = run_stage15_animatic_gate(tl, out_dir=td / "noff", dry_run=False)
            self.assertEqual(r_noff["mode"], "manifest_fallback")
            self.assertEqual(r_noff["fallback_reason"], "ffmpeg_not_found")
            self.assertFalse(r_noff["video_rendered"])

            # 3) 3-style still-frame gate hook
            styles = [
                {"style_id": "cel_dusk", "label": "Cel Dusk", "palette_hex": "#2A3B4C"},
                {"style_id": "watercolor_rain", "label": "Watercolor Rain", "palette_hex": "#3B5249"},
                {"style_id": "ink_noir", "label": "Ink Noir", "palette_hex": "#1B1E24"},
            ]
            r_wait = run_stage15_animatic_gate(tl, out_dir=td / "wait", dry_run=True, style_candidates=styles)
            self.assertFalse(r_wait["passed"])
            self.assertEqual(r_wait["style_gate"]["status"], "awaiting_selection")
            self.assertTrue(r_wait["style_gate"]["exact_three_pack"])

            r_ok = run_stage15_animatic_gate(tl, out_dir=td / "ok", dry_run=True, style_candidates=styles, selected_style_id="cel_dusk")
            self.assertTrue(r_ok["passed"])
            self.assertEqual(r_ok["style_gate"]["status"], "approved")
            with self.assertRaises(ValueError):
                evaluate_style_frame_gate(styles, selected_style_id="missing_id")

            # 4) Exercise real ffmpeg if available on host (must stay under 10s CPU target).
            if find_ffmpeg() is not None:
                r_ff = run_stage15_animatic_gate(tl, out_dir=td / "real_ff", dry_run=False, width=320, height=180)
                self.assertTrue(r_ff["within_10s_target"], f"Animatic exceeded 10s: {r_ff['elapsed_ms']}ms")
                if r_ff["video_rendered"]:
                    self.assertTrue(Path(r_ff["animatic_mp4_path"]).is_file())
                    self.assertGreater(Path(r_ff["animatic_mp4_path"]).stat().st_size, 0)


class TestNleExporterAndCli(unittest.TestCase):
    def test_fcp7_xml_otio_srt_zero_drift_html_and_hyperframes(self) -> None:
        turns = [
            DialogueTurnSpec("c1", "akira", "站台钟停了。", voice_mode="on_screen", wav_duration_s=1.25),
            DialogueTurnSpec("c2", "ren", "指针还差三格。", voice_mode="O.S.", wav_duration_s=2.0, offscreen_breathing=True),
            DialogueTurnSpec("c3", "akira", "", voice_mode="O.S.", role="reaction"),
            DialogueTurnSpec("c4", "ren", "走吧。", voice_mode="on_screen", wav_duration_s=0.9, role="closeout_anchor"),
        ]
        tl = compose_audio_first_subshots(turns, title="Station Export", timeline_id="tl_exp", fps=24)
        svg_txt, _ = render_overhead_180_axis_svg(tl.subshots)

        xml_txt = export_fcp7_xml(tl)
        xroot = ET.fromstring(xml_txt)
        self.assertEqual(xroot.tag, "xmeml")
        self.assertEqual(xroot.attrib["version"], "4")
        self.assertGreaterEqual(len(xroot.findall(".//video/track/clipitem")), 3)
        self.assertGreaterEqual(len(xroot.findall(".//audio/track/clipitem")), 3)

        otio = export_otio_json(tl)
        self.assertEqual(otio["OTIO_SCHEMA"], "Timeline.1")
        self.assertEqual(otio["tracks"]["OTIO_SCHEMA"], "Stack.1")
        json.dumps(otio, allow_nan=False)

        srt = export_srt_captions(tl)
        drift = verify_srt_drift_ms(srt, tl)
        self.assertTrue(drift["passed"], drift)
        self.assertEqual(drift["max_drift_ms"], 0)
        self.assertIn("[O.S.] 指针还差三格。", srt)

        hf = build_hyperframes_manifest(tl)
        self.assertEqual(hf["engine"], "hyperframes")
        self.assertEqual(hf["license_spdx"], "Apache-2.0")
        self.assertTrue(hf["deterministic"])
        self.assertTrue(hf["zero_commercial_framework_lockin"])

        receipt = export_review_receipt_html(tl, svg_axis_map=svg_txt)
        for ext_pat in (r'src=["\']https?://', r'href=["\']https?://', r'url\(["\']?https?://', r'@import\b'):
            self.assertIsNone(re.search(ext_pat, receipt, re.IGNORECASE), f"External CDN ref {ext_pat}")
        self.assertIn("<svg", receipt)

        with tempfile.TemporaryDirectory(prefix="koma_exp_") as tmp:
            bundle = export_nle_bundle(tl, out_dir=tmp, svg_axis_map=svg_txt)
            self.assertEqual(bundle["srt_drift"]["max_drift_ms"], 0)
            for p_str in bundle["files"].values():
                p = Path(p_str)
                self.assertTrue(p.is_file())
                raw = p.read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                self.assertNotIn(b"\r", raw)

    def test_cli_animatic_only_torch_free(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koma_cli_anim_") as tmp:
            proc = subprocess.run(
                [
                    sys.executable, "-X", "utf8", "-B", "-m", "koma_h3.cli",
                    "--wish", "Create a 20s cel-shaded rain station mystery short",
                    "--animatic-only", "--dry-run", "--out-dir", tmp, "--json",
                ],
                cwd=str(REPO_ROOT), env=_clean_env(), capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            summary = json.loads(proc.stdout, parse_constant=_reject_nonfinite)
            self.assertTrue(summary["animatic_only"])
            self.assertTrue(summary["animatic_gate"]["passed"])
            self.assertEqual(summary["nle_export"]["srt_drift"]["max_drift_ms"], 0)
            self.assertEqual(summary["nle_export"]["engine"], "hyperframes")
            self.assertNotIn("C:" + "\\" + "Users" + "\\", json.dumps(summary, allow_nan=False))

    def test_lazy_imports_encoding_loc_caps_and_allow_nan(self) -> None:
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import koma_h3.timing.subshot_composer; "
            "import koma_h3.harness.animatic_gate; "
            "import koma_h3.export; "
            "import koma_h3.export.nle_exporter; "
            "import koma_h3.cli; "
            "banned = ('torch', 'scipy', 'cv2', 'PIL', 'onnxruntime', 'diffusers', 'transformers', 'numpy'); "
            "leaked = [m for m in banned if m in sys.modules]; "
            "assert not leaked, f'leaked={leaked}'; "
            "print('CLEAN_IMPORTS')"
        )
        proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", probe], cwd=str(REPO_ROOT), env=_clean_env(), capture_output=True, text=True, encoding="utf-8", check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("CLEAN_IMPORTS", proc.stdout)

        caps = {
            "koma_h3/timing/subshot_composer.py": 380,
            "koma_h3/harness/animatic_gate.py": 350,
            "koma_h3/export/__init__.py": 250,
            "koma_h3/export/nle_exporter.py": 420,
            "koma_h3/cli.py": 520,
        }
        banned_vs = "video" + "_" + "studio"
        home_re = re.compile(r"(?:[A-Za-z]:\\+" + "Users" + r"\\+|" + "file" + ":///|/" + "home" + r"/[A-Za-z0-9._-]+/)")
        for rel, cap in caps.items():
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}")
            self.assertNotIn(b"\r", raw, f"CRLF in {rel}")
            txt = raw.decode("utf-8")
            loc = len(txt.splitlines())
            self.assertLessEqual(loc, cap, f"{rel}: {loc} > {cap}")
            self.assertNotIn(banned_vs, txt.lower(), rel)
            self.assertIsNone(home_re.search(txt), f"local path in {rel}")
            tree = ast.parse(txt, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("dump", "dumps"):
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "json":
                        kw = {k.arg: k.value for k in node.keywords if k.arg}
                        self.assertIn("allow_nan", kw, f"{rel}:{node.lineno}")
                        self.assertIsInstance(kw["allow_nan"], ast.Constant)
                        self.assertIs(kw["allow_nan"].value, False)


if __name__ == "__main__":
    unittest.main()
