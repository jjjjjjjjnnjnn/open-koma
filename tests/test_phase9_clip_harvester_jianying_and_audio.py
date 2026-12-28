# SPDX-License-Identifier: Apache-2.0
"""Phase 9 verification: clip harvester, JianYing 0.3.x parity, 60fps bgr24 pipe, and audio energy."""
from __future__ import annotations

import ast
import enum
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.v3 import (
    BeatFxShotSpec,
    KeyMomentSpec,
    build_ffmpeg_bgr24_pipe_command,
    build_half_beat_grid,
    build_jianying_draft_spec,
    detect_buildup_to_drop_rises,
    export_jianying_draft,
    find_top_chorus_windows,
    harvest_ai_clip_moments,
    plan_harvested_edl,
    render_beat_fx_shot,
    render_edl_to_mp4_pipe,
    validate_edl_frame_coverage,
)


def _synth_clip(frames: int = 24, h: int = 48, w: int = 64, rgb: tuple[int, int, int] = (50, 75, 110), *, tail_black: bool = False, tail_stall: bool = False, grain: bool = False):
    import numpy as np
    rng = np.random.default_rng(7)
    seq = np.zeros((frames, h, w, 3), dtype=np.uint8)
    seq[:] = np.asarray(rgb, dtype=np.uint8)
    for t in range(frames):
        tx = t if not (tail_stall and t >= frames - 4) else (frames - 5)
        x0 = min(w - 18, 6 + tx * 2 + (10 if tx == frames // 2 else 0))
        seq[t, 12:36, x0:x0 + 16] = (235, 225, 205)
        if grain:
            noise = rng.integers(-18, 19, size=(h, w, 3), dtype=np.int16)
            seq[t] = np.clip(seq[t].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if tail_black:
        seq[-3:] = 1
    return seq


def _build_fake_pyjianying_v03() -> tuple[types.ModuleType, dict[str, object]]:
    state: dict[str, object] = {"segments": [], "tracks": [], "saved": False, "keyframes": [], "transitions": [], "track_intervals": {}}

    class _TrackType:
        video = "video"
        audio = "audio"
        text = "text"

    class _TrackSpec:
        def __init__(self, tt: str, name: str) -> None:
            self.tt = tt; self.name = name

    class _Timerange:
        def __init__(self, start: int, duration: int) -> None:
            self.start = start; self.duration = duration

    class _KeyframeProperty:
        uniform_scale = "uniform_scale"

    class _TrVal:
        def __init__(self, name: str, is_vip: bool) -> None:
            self.name = name; self.is_vip = is_vip

    class _TransitionType(enum.Enum):
        闪白 = _TrVal("闪白", False)
        vip_fx = _TrVal("vip_fx", True)

        @property
        def is_vip(self) -> bool:
            return self.value.is_vip

    class _VideoMaterial:
        def __init__(self, path: str) -> None:
            self.path = path; self.duration = 2_000_000

    class _AudioMaterial:
        def __init__(self, path: str) -> None:
            self.path = path; self.duration = 5_000_000

    class _VideoSegment:
        def __init__(self, mat: object, target_timerange: object, source_timerange: object = None, speed: object = None, volume: float = 1.0) -> None:
            self.mat = mat; self.target = target_timerange; self.source = source_timerange; self.speed = speed; self.volume = volume
            self.target_timerange = target_timerange

        def add_keyframe(self, prop: object, offset_us: int, val: float) -> None:
            state["keyframes"].append((prop, offset_us, val))  # type: ignore[union-attr]

        def add_transition(self, tr: object, duration: str = "0.1s") -> None:
            state["transitions"].append((getattr(tr, "name", str(tr)), duration))  # type: ignore[union-attr]

    class _AudioSegment:
        def __init__(self, mat: object, target_timerange: object, source_timerange: object = None, volume: float = 1.0) -> None:
            self.mat = mat; self.target = target_timerange; self.source = source_timerange; self.volume = volume
            self.target_timerange = target_timerange

    class _TextSegment:
        def __init__(self, text: str, timerange: object) -> None:
            self.text = text; self.timerange = timerange
            self.target_timerange = timerange

    class _ScriptFile:
        def append_tracks(self, specs: list[object]) -> None:
            state["tracks"].extend((s.tt, s.name) for s in specs)  # type: ignore[union-attr]

        def add_segment(self, seg: object, track_name: str) -> None:
            tr = seg.target_timerange  # type: ignore[attr-defined]
            s0, s1 = int(tr.start), int(tr.start) + int(tr.duration)
            intervals = state["track_intervals"].setdefault(track_name, [])  # type: ignore[union-attr]
            for p0, p1 in intervals:
                if s0 < p1 and s1 > p0:
                    raise RuntimeError(f"SegmentOverlap on {track_name}: ({s0},{s1}) vs ({p0},{p1})")
            intervals.append((s0, s1))
            state["segments"].append((track_name, seg))  # type: ignore[union-attr]

        def save(self) -> None:
            state["saved"] = True

    class _DraftFolder:
        def __init__(self, root: str) -> None:
            self.root = root

        def create_draft(self, name: str, width: int, height: int, fps: int = 24, maintrack_adsorb: bool = False, allow_replace: bool = True) -> _ScriptFile:
            out_dir = Path(self.root) / name
            if out_dir.exists() and allow_replace:
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "draft_meta_info.json").write_text(json.dumps({"draft_id": "OLD", "draft_name": "old"}), encoding="utf-8")
            state["created"] = (name, width, height, fps, maintrack_adsorb, allow_replace)
            state["track_intervals"] = {}; state["segments"] = []; state["tracks"] = []
            state["keyframes"] = []; state["transitions"] = []; state["saved"] = False
            return _ScriptFile()

    mod = types.ModuleType("pyJianYingDraft")
    mod.DraftFolder = _DraftFolder  # type: ignore[attr-defined]
    mod.TrackType = _TrackType  # type: ignore[attr-defined]
    mod.TrackSpec = _TrackSpec  # type: ignore[attr-defined]
    mod.Timerange = _Timerange  # type: ignore[attr-defined]
    mod.KeyframeProperty = _KeyframeProperty  # type: ignore[attr-defined]
    mod.TransitionType = _TransitionType  # type: ignore[attr-defined]
    mod.VideoMaterial = _VideoMaterial  # type: ignore[attr-defined]
    mod.AudioMaterial = _AudioMaterial  # type: ignore[attr-defined]
    mod.VideoSegment = _VideoSegment  # type: ignore[attr-defined]
    mod.AudioSegment = _AudioSegment  # type: ignore[attr-defined]
    mod.TextSegment = _TextSegment  # type: ignore[attr-defined]
    return mod, state


class TestPhase9NleJianying(unittest.TestCase):
    def test_spec_preserves_optional_fields_and_validates(self) -> None:
        tl = {
            "fps": 60,
            "bgm_path": "audio/bgm.wav",
            "shots": [
                {"shot_id": "s0", "frame_count": 30, "media_path": "clips/s0.mp4", "audio_path": "audio/s0.wav", "dialogue_text": "Yo", "speed": 1.5, "zoom_start": 1.0, "zoom_end": 1.12, "transition": "闪白", "source_duration_us": 750000},
                {"shot_id": "s1", "frame_count": 30, "media_path": "clips/s1.mp4", "audio_path": "audio/s1.wav"},
            ],
        }
        spec = build_jianying_draft_spec(tl, script_name="p9_spec")
        v0 = spec["tracks"]["video_track"][0]
        self.assertEqual(v0["media_path"], "clips/s0.mp4")
        self.assertEqual(v0["speed"], 1.5)
        self.assertEqual(v0["zoom_start"], 1.0)
        self.assertEqual(v0["zoom_end"], 1.12)
        self.assertEqual(v0["transition"], "闪白")
        self.assertEqual(v0["source_duration_us"], 750000)
        self.assertEqual(spec["bgm_path"], "audio/bgm.wav")
        kinds = [a["kind"] for a in spec["tracks"]["audio_track"]]
        self.assertEqual(kinds, ["dialogue", "clip_audio", "bgm"])

        for bad in ({"speed": 0}, {"speed": -1}, {"speed": True}, {"speed": float("nan")}, {"zoom_start": 0}, {"zoom_end": float("inf")}, {"source_duration_us": 0}, {"source_duration_us": -1}, {"source_duration_us": True}, {"transition": "   "}, {"media_path": "a\nb"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_jianying_draft_spec({"fps": 24, "shots": [{"shot_id": "x", "frame_count": 24, **bad}]})
        # P2: zero-frame shot emits no clip_audio; control chars in drafts_dir rejected.
        zf = build_jianying_draft_spec({"fps": 24, "shots": [{"shot_id": "z", "frame_count": 0, "audio_path": "a.wav"}]})
        self.assertEqual(zf["tracks"]["audio_track"], [])
        with self.assertRaises(ValueError):
            export_jianying_draft({"fps": 24, "shots": [{"shot_id": "z", "frame_count": 24}]}, "bad\ndir")

    def test_pyjianying_v03_mock_and_missing_media_fallback(self) -> None:
        fake_mod, state = _build_fake_pyjianying_v03()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            v0, v1, v2, a0 = td_p / "c0.mp4", td_p / "c1.mp4", td_p / "c2.mp4", td_p / "bgm.wav"
            v0.write_bytes(b"mp4"); v1.write_bytes(b"mp4"); v2.write_bytes(b"mp4"); a0.write_bytes(b"wav")
            tl = {
                "fps": 60, "bgm_path": str(a0),
                "shots": [
                    {"shot_id": "s0", "frame_count": 30, "media_path": str(v0), "audio_path": str(a0), "speed": 2.0, "zoom_start": 1.0, "zoom_end": 1.1, "transition": "闪白", "dialogue_text": "Hi", "audio_out_tail_ms": 200},
                    {"shot_id": "s1", "frame_count": 30, "media_path": str(v1), "audio_path": str(a0), "transition": "vip_fx"},
                    {"shot_id": "s2", "frame_count": 3, "media_path": str(v2), "transition": "闪白"},
                ],
            }
            with mock.patch.dict(sys.modules, {"pyJianYingDraft": fake_mod}):
                summary = export_jianying_draft(tl, td_p / "drafts", script_name="v03_ok", width=1920, height=1080)
            self.assertEqual(summary["backend_used"], "pyJianYingDraft")
            self.assertTrue(state["saved"])
            # P0 #1: draft_meta.json MUST survive DraftFolder.create_draft(rmtree)!
            self.assertTrue((td_p / "drafts" / "v03_ok" / "draft_meta.json").is_file())
            self.assertEqual(state["created"], ("v03_ok", 1920, 1080, 60, False, True))
            # P0 #2: isolated BGM track + extra lane for J/L-cut overlap.
            track_names = [tn for _, tn in state["tracks"]]  # type: ignore[union-attr]
            self.assertIn("BGM", track_names)
            self.assertIn("AudioLane2", track_names)
            # P1 #3: speed=2.0 without source_duration_us computes src_dur_us = dst_dur_us * 2.0.
            v_segs = [s for tname, s in state["segments"] if tname == "MainVideo"]  # type: ignore[union-attr]
            self.assertEqual(v_segs[0].source.duration, v_segs[0].target.duration * 2)
            self.assertIsNone(v_segs[1].speed)
            # P1 #5: vip_fx skipped, short 3-frame (50ms) transition skipped, dunder skipped.
            self.assertEqual(state["transitions"], [("闪白", "0.1s")])
            self.assertEqual(len(state["keyframes"]), 2)
            meta = json.loads((td_p / "drafts" / "v03_ok" / "draft_meta_info.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["draft_name"], "v03_ok")
            self.assertNotEqual(meta["draft_id"], "OLD")
            self.assertEqual(meta["tm_duration"], 1_050_000)

            # Missing media triggers clean offline fallback and removes stale draft_meta_info.json.
            fb_dir = td_p / "drafts" / "v03_fb"
            fb_dir.mkdir(parents=True, exist_ok=True)
            (fb_dir / "draft_meta_info.json").write_text("{}", encoding="utf-8")
            bad_tl = {"fps": 24, "shots": [{"shot_id": "s0", "frame_count": 24, "media_path": str(td_p / "nope.mp4")}]}
            with mock.patch.dict(sys.modules, {"pyJianYingDraft": fake_mod}):
                fb = export_jianying_draft(bad_tl, td_p / "drafts", script_name="v03_fb")
            self.assertEqual(fb["backend_used"], "offline_json_spec_fallback")
            self.assertFalse((fb_dir / "draft_meta_info.json").exists())
            self.assertTrue((fb_dir / "draft_meta.json").is_file())
            self.assertIn("FileNotFoundError", fb["fallback_reason"])


class TestPhase9Harvester(unittest.TestCase):
    def test_harvest_trims_tails_splits_cuts_and_suppresses_grain(self) -> None:
        import numpy as np
        a = _synth_clip(24, rgb=(40, 70, 110), tail_black=True)
        b = _synth_clip(24, rgb=(160, 50, 60), tail_stall=True)
        combined = np.concatenate([a[:14], b], axis=0)
        res = harvest_ai_clip_moments({"combo": combined, "grainy": _synth_clip(18, grain=True)}, fps=24.0, min_moment_s=0.25, max_moment_s=1.0)
        self.assertTrue(res["passed"])
        self.assertGreaterEqual(len(res["cut_indices_by_source"]["combo"]), 1)
        self.assertGreaterEqual(res["trimmed_tail_count"], 1)
        self.assertTrue(all(isinstance(m["signature"], list) and len(m["signature"]) == 6 for m in res["moments"]))

        with self.assertRaises(ValueError):
            harvest_ai_clip_moments([], fps=24.0)
        with self.assertRaises(ValueError):
            harvest_ai_clip_moments(np.zeros((10, 16, 16, 3), dtype=bool), fps=24.0)
        with self.assertRaises(ValueError):
            harvest_ai_clip_moments(a, fps=True)  # type: ignore[arg-type]

    def test_plan_harvested_edl_pin_exclude_lead_snap_and_recycle(self) -> None:
        m1 = KeyMomentSpec("m1", "c1", 0, 4, 8, 12, 0.0, 0.1667, 0.3333, 0.5, 0.5, "high", 12.0, 5.0, 120.0, False, (0.2, 0.3, 0.4, 0.1, 0.1, 0.1))
        m2 = KeyMomentSpec("m2", "c2", 0, 5, 9, 12, 0.0, 0.2083, 0.375, 0.5, 0.5, "low", 2.0, 1.0, 110.0, False, (0.3, 0.3, 0.4, 0.1, 0.1, 0.1))
        slots = [
            {"slot_id": "a", "target_s": 0.05, "duration_s": 0.45, "energy_tier": "low", "host_start_s": 0.0, "host_end_s": 0.5},
            {"slot_id": "b", "target_s": 0.6, "duration_s": 0.5, "energy_tier": "high"},
        ]
        edl = plan_harvested_edl([m1, m2], slots, pin={"a": "m1"}, lead_s=0.04, snap_to_host_boundary=True)
        self.assertTrue(edl["passed"])
        self.assertEqual(edl["assignments"][0]["moment_id"], "m1")
        self.assertTrue(edl["assignments"][0]["pinned"])
        self.assertTrue(edl["assignments"][0]["snapped_to_host"])
        self.assertEqual(edl["assignments"][1]["moment_id"], "m2")

        # Exclude blocks pinned moment.
        blocked = plan_harvested_edl([m1, m2], slots, pin={"a": "m1"}, exclude=("m1",))
        self.assertFalse(blocked["passed"])
        self.assertIn("pinned_moment_unavailable", blocked["defects"])

        # Recycling triggers excess_shot_recycling.
        rec = plan_harvested_edl([m1], [{"slot_id": "s1", "target_s": 0.0, "duration_s": 0.5}, {"slot_id": "s2", "target_s": 0.5, "duration_s": 0.5}])
        self.assertFalse(rec["passed"])
        self.assertIn("excess_shot_recycling", rec["defects"])
        # P1 #8: KeyMomentSpec cross-field invariants.
        with self.assertRaises(ValueError):
            KeyMomentSpec("bad", "c1", 0, 8, 4, 12, 0.0, 0.33, 0.16, 0.5, 0.5, "low", 1.0, 1.0, 100.0, False, (0.2,) * 6)
        with self.assertRaises(ValueError):
            KeyMomentSpec("bad", "c1", 0, 4, 8, 12, 0.0, 0.1667, 0.3333, 0.5, 0.9, "low", 1.0, 1.0, 100.0, False, (0.2,) * 6)
        # P1 #9 & P2 #11: snap_to_host_boundary never overflows host_end_s; exclude rejects non-str.
        ov = plan_harvested_edl([m1], [{"slot_id": "o1", "target_s": 0.1, "duration_s": 0.4, "host_start_s": 0.0, "host_end_s": 0.45}], snap_to_host_boundary=True)
        self.assertLessEqual(ov["assignments"][0]["dst_end_s"], 0.45 + 1e-4)
        self.assertGreaterEqual(ov["assignments"][0]["dst_start_s"], 0.0)
        with self.assertRaises(ValueError):
            plan_harvested_edl([m1], slots[:1], exclude=[123])  # type: ignore[list-item]


class TestPhase9BeatFxPipeAndAudio(unittest.TestCase):
    def test_beat_fx_zoom_bump_vignette_tail_fade_and_coverage(self) -> None:
        import numpy as np
        fr = np.full((64, 64, 3), 180, dtype=np.uint8)
        fr[16:48, 16:48] = (240, 120, 80)
        sp = BeatFxShotSpec("s0", "act1", 0.0, 0.5, "c0", zoom_start=1.0, zoom_end=1.15, center_x=0.45, center_y=0.55, bump_at_s=0.2, bump_zoom=0.05, vignette=0.4, tail_fade_s=0.1)
        out = render_beat_fx_shot([fr] * 10, sp, fps=60.0)
        self.assertEqual(out["output_frame_count"], 30)
        self.assertLess(float(out["frames"][-1].mean()), float(out["frames"][0].mean()) * 0.25)

        with self.assertRaises(ValueError):
            BeatFxShotSpec("bad", "a1", 0.0, 0.5, "c0", zoom_start=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BeatFxShotSpec("bad", "a1", 0.0, 0.5, "c0", vignette=1.5)

        ok = validate_edl_frame_coverage([BeatFxShotSpec("a", "1", 0.0, 0.5, "x"), BeatFxShotSpec("b", "2", 0.5, 0.5, "y")], total_frames=60, fps=60.0)
        self.assertTrue(ok["passed"]); self.assertEqual(ok["covered_frames"], 60)
        bad = validate_edl_frame_coverage([BeatFxShotSpec("a", "1", 0.0, 0.5, "x"), BeatFxShotSpec("b", "2", 0.4, 0.4, "y")], total_frames=60, fps=60.0)
        self.assertFalse(bad["passed"])
        self.assertIn("edl_frame_overlap", bad["defects"]); self.assertIn("edl_frame_gap", bad["defects"])
        # P2 #12: out-of-order non-overlapping shots report edl_out_of_order cleanly (no bogus gap/overlap).
        ooo = validate_edl_frame_coverage([BeatFxShotSpec("b", "2", 0.5, 0.5, "y"), BeatFxShotSpec("a", "1", 0.0, 0.5, "x")], total_frames=60, fps=60.0)
        self.assertFalse(ooo["passed"]); self.assertEqual(ooo["defects"], ["edl_out_of_order"])
        # P2 #12: tail_fade_s > duration_s does not dim frame 0.
        sp_long = BeatFxShotSpec("tf", "1", 0.0, 0.2, "c0", tail_fade_s=5.0)
        out_long = render_beat_fx_shot([fr] * 4, sp_long, fps=60.0)
        self.assertAlmostEqual(float(out_long["frames"][0].mean()), float(fr.mean()), delta=1.5)

    def test_ffmpeg_bgr24_pipe_command_and_mocked_streaming(self) -> None:
        import numpy as np
        cmd = build_ffmpeg_bgr24_pipe_command("out.mp4", width=1280, height=720, fps=60, audio_path="bgm.wav", crf=17)
        self.assertIn("bgr24", cmd); self.assertIn("yuv420p", cmd)
        self.assertNotIn("-filter_complex", cmd)
        with self.assertRaises(ValueError):
            build_ffmpeg_bgr24_pipe_command("out.mp4", width=1281, height=720)
        with self.assertRaises(ValueError):
            build_ffmpeg_bgr24_pipe_command("out.mp4", width=64, height=64, crf=True)  # type: ignore[arg-type]
        # P1 #6: reject leading '-' arg injection.
        for bad_kw in ({"out_path": "-evil.mp4"}, {"audio_path": "-bad.wav"}, {"ffmpeg_bin": "-ffmpeg"}):
            with self.subTest(bad_kw=bad_kw), self.assertRaises(ValueError):
                build_ffmpeg_bgr24_pipe_command(bad_kw.get("out_path", "out.mp4"), width=64, height=64, audio_path=bad_kw.get("audio_path"), ffmpeg_bin=bad_kw.get("ffmpeg_bin", "ffmpeg"))

        written = bytearray()

        class _FakeProc:
            def __init__(self, *args: object, **kwargs: object) -> None:
                # Must never use subprocess.PIPE for stderr (Windows deadlock guard).
                assert kwargs.get("stderr") != subprocess.PIPE
                self.stdin = self

            def write(self, b: bytes) -> int:
                written.extend(b); return len(b)

            @property
            def closed(self) -> bool:
                return False

            def close(self) -> None:
                return None

            def wait(self) -> int:
                return 0

            def poll(self) -> int:
                return 0

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "demo.mp4"
            fr = np.zeros((16, 16, 3), dtype=np.uint8)
            with mock.patch("koma_h3.v3.satsuei.beat_fx_compositor_v3.subprocess.Popen", _FakeProc):
                rep = render_edl_to_mp4_pipe([fr, fr, fr], out_p, width=16, height=16, fps=60)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["frames_written"], 3)
            self.assertEqual(len(written), 3 * 16 * 16 * 3)

            # P1 #7: empty iterator raises BEFORE Popen is even called.
            with mock.patch("koma_h3.v3.satsuei.beat_fx_compositor_v3.subprocess.Popen", side_effect=AssertionError("Popen must not run")):
                with self.assertRaises(ValueError):
                    render_edl_to_mp4_pipe([], out_p, width=16, height=16)

            # P1 #7: BrokenPipeError on close/write does not mask error and cleans up proc.
            killed = {"n": 0}

            class _BrokenProc(_FakeProc):
                def write(self, b: bytes) -> int:
                    raise BrokenPipeError("broken pipe")

                def close(self) -> None:
                    raise OSError("close failed")

                def poll(self) -> None:
                    return None

                def kill(self) -> None:
                    killed["n"] += 1

            with mock.patch("koma_h3.v3.satsuei.beat_fx_compositor_v3.subprocess.Popen", _BrokenProc):
                with self.assertRaises(RuntimeError) as ctx:
                    render_edl_to_mp4_pipe([fr, fr], out_p, width=16, height=16, fps=60)
            self.assertIn("broken pipe", str(ctx.exception))
            self.assertEqual(killed["n"], 1)

    def test_audio_chorus_rise_and_half_beat_grid(self) -> None:
        import numpy as np
        sr = 8000
        t = np.arange(sr * 12, dtype=np.float64) / float(sr)
        env = np.where((t >= 4.0) & (t < 8.0), 0.8, 0.1)
        x = env * np.sin(2.0 * np.pi * 440.0 * t)
        ch = find_top_chorus_windows(x, sr, window_s=2.0, top_k=2, hop_s=0.25)
        self.assertEqual(len(ch["windows"]), 2)
        self.assertGreater(ch["windows"][0]["rms"], ch["windows"][1]["rms"])
        self.assertTrue(3.5 <= ch["windows"][0]["start_s"] <= 6.5)

        rs = detect_buildup_to_drop_rises(x, sr, rise_ratio_min=1.5)
        self.assertGreaterEqual(rs["event_count"], 1)
        self.assertTrue(any(3.5 <= e["time_s"] <= 4.5 for e in rs["events"]))
        # P2 #13: near-silence (-74 dBFS) must not trigger fake rise_ratio=200.
        tiny_env = np.where(t >= 5.0, 2e-4, 1e-6)
        tiny = tiny_env * np.sin(2.0 * np.pi * 440.0 * t)
        self.assertEqual(detect_buildup_to_drop_rises(tiny, sr, rise_ratio_min=1.5)["event_count"], 0)

        grid = build_half_beat_grid([0.0, 0.5, 1.0])
        self.assertEqual(grid, [0.0, 0.25, 0.5, 0.75, 1.0])
        for bad in ([], [0.5, 0.5], [1.0, 0.5], [float("nan")], [True], [0.0, 5e-7]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_half_beat_grid(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_top_chorus_windows(x, sr, window_s=30.0)
        with self.assertRaises(ValueError):
            find_top_chorus_windows(np.asarray([True, False, True]), sr, window_s=0.0001)


class TestPhase9CleanImportsAndHygiene(unittest.TestCase):
    def test_zero_top_level_heavy_imports_in_phase9_files(self) -> None:
        banned = {"torch", "cv2", "numpy", "scipy", "PIL", "onnxruntime"}
        rels = (
            "koma_h3/v3/nle_jianying.py",
            "koma_h3/v3/satsuei/clip_harvester_v3.py",
            "koma_h3/v3/satsuei/beat_fx_compositor_v3.py",
            "koma_h3/v3/audio/beat_energy_v3.py",
            "benchmarks/koma_bench/v062_fixtures.py",
        )
        for rel in rels:
            raw = (REPO_ROOT / rel).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), rel)
            self.assertNotIn(b"\r", raw, rel)
            tree = ast.parse(raw.decode("utf-8"), rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], banned, rel)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned, rel)


if __name__ == "__main__":
    unittest.main()
