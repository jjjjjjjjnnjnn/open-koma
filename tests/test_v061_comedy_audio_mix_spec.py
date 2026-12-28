# SPDX-License-Identifier: Apache-2.0
"""Offline CPU-only unit tests for v0.6.1 declarative comedy audio mix spec and open_koma_qa --audio-mix."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from koma_h3.v3 import (
    DEFAULT_COMEDY_MIX_DEFAULTS,
    PROP_MASS_HPF_HZ,
    VALID_BRIDGE_KINDS,
    VALID_MASS_CLASSES,
    FoleyMassCueSpec,
    JlCutBridgeSpec,
    MaDropPocketSpec,
    audit_audio_gravity_and_space,
    audit_cut_audio_continuity,
    build_chained_edit_timeline_plan,
    build_comedy_audio_mix_plan,
    plan_chained_h3_windows,
    synthesize_bgm_ducking_envelope,
    validate_comedy_audio_mix_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_MANIFEST = REPO_ROOT.parent / "playground" / "chibi-static-thor-v2" / "edit_manifest.json"


def _simple_timeline() -> dict[str, list[dict[str, float | str]]]:
    return {
        "timeline": [
            {"id": "S01", "duration_s": 4.0},
            {"id": "S02", "duration_s": 1.0},
            {"id": "S03", "duration_s": 3.0},
            {"id": "S04", "duration_s": 2.0},
        ]
    }


def _baseline_plan() -> dict[str, object]:
    return build_comedy_audio_mix_plan(
        _simple_timeline(),
        ma_drops=[MaDropPocketSpec("ma_1", 3.6, 4.4, duck_db=-24.0, ramp_ms=35.0, reason="stun")],
        jl_bridges=[JlCutBridgeSpec(2, bridge_kind="j_cut", offset_s=0.25, label="s04_prelap")],
        foley_cues=[FoleyMassCueSpec("bell_chime", 4.5, 4.9, mass_class="light_prop")],
        dialogue_spans_s=[(1.0, 2.0), (5.5, 6.5)],
        tail_fade_s=1.0,
    )


class TestZeroHeavyImports(unittest.TestCase):
    def test_comedy_mix_spec_pure_stdlib_import(self) -> None:
        code = (
            "import sys;"
            "import koma_h3.v3.audio.comedy_mix_spec;"
            "bad=[m for m in ('numpy','scipy','torch','cv2','PIL') if m in sys.modules];"
            "assert not bad, f'heavy imports loaded: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestComedyMixSpecRoundTrip(unittest.TestCase):
    def test_end_to_end_chained_plan_to_audio_audits(self) -> None:
        self.assertEqual(VALID_BRIDGE_KINDS, ("j_cut", "l_cut"))
        self.assertEqual(VALID_MASS_CLASSES, ("light_prop", "medium_prop", "heavy_impact"))
        self.assertEqual(DEFAULT_COMEDY_MIX_DEFAULTS["bgm_target_dbfs"], -26.0)
        self.assertEqual(DEFAULT_COMEDY_MIX_DEFAULTS["target_lufs"], -18.5)

        shots = [
            plan_chained_h3_windows("S01", 5.0, region="CN", vram_gb=8.0),
            plan_chained_h3_windows("S02", 0.92, region="CN", vram_gb=8.0),
            plan_chained_h3_windows("S03", 3.0, region="CN", vram_gb=8.0),
            plan_chained_h3_windows("S04", 3.0, region="CN", vram_gb=8.0),
        ]
        chained = build_chained_edit_timeline_plan(shots, act_break_after_shot_id="S02")
        self.assertTrue(chained["edit_continuity_preflight"]["passed"])

        # Cut index 0 sits between S01 and S02; place a Ma pocket around it.
        cut0 = sum(seg["duration_s"] for seg in chained["timeline"][:1])
        dlg_span = (1.0, 2.5)
        foley_span = (cut0 + 1.5, cut0 + 1.9)
        plan = build_comedy_audio_mix_plan(
            chained,
            ma_drops=[MaDropPocketSpec("ma_zap", cut0 - 0.35, cut0 + 0.35, duck_db=-24.0, ramp_ms=35.0, reason="zap_stun")],
            jl_bridges=[
                JlCutBridgeSpec(1, bridge_kind="l_cut", offset_s=0.20, label="slipper_ringout"),
                {"cut_index": 3, "bridge_kind": "j_cut", "offset_s": 0.25, "label": "s04_prelap"},
            ],
            foley_cues=[
                FoleyMassCueSpec("cup_clink", foley_span[0], foley_span[1], mass_class="light_prop"),
                {"label": "fridge_thud", "start_s": 0.5, "end_s": 0.8, "mass_class": "heavy_impact"},
            ],
            dialogue_spans_s=[dlg_span],
            tail_fade_s=1.2,
        )
        self.assertTrue(plan["validation"]["passed"], msg=str(plan["validation"]))
        self.assertIn(0, plan["validation"]["allow_intentional_ma_cuts"])
        self.assertEqual(plan["foley_cues"][0]["hpf_hz"], PROP_MASS_HPF_HZ["light_prop"])
        self.assertAlmostEqual(plan["jl_bridges"][0]["cut_time_s"], plan["cut_times_s"][1], places=5)
        json.dumps(plan, ensure_ascii=False, allow_nan=False)

        sr = 48000
        env_pack = synthesize_bgm_ducking_envelope(plan, sr=sr)
        env = env_pack["envelope"]
        self.assertEqual(env.dtype, np.float32)
        self.assertEqual(env.shape[0], int(round(plan["total_duration_s"] * sr)))
        self.assertEqual(float(env[-1]), 0.0)
        self.assertAlmostEqual(float(np.min(env)), 0.0, places=5)
        mid_ma_idx = int(round(cut0 * sr))
        self.assertAlmostEqual(float(env[mid_ma_idx]), 10.0 ** (-24.0 / 20.0), places=3)

        t = np.arange(env.shape[0], dtype=np.float64) / float(sr)
        # Continuous stereo BGM bed (~ -26 dBFS RMS) ducked smoothly by envelope.
        bgm_amp = 10.0 ** (-26.0 / 20.0) * math.sqrt(2.0)
        bgm = np.stack([bgm_amp * np.sin(2.0 * math.pi * 220.0 * t), bgm_amp * np.sin(2.0 * math.pi * 330.0 * t)], axis=1)
        mix = bgm * env[:, None]

        # Stereo room-reverbed dialogue (side energy strong enough for >= -18 dB).
        d0, d1 = int(round(dlg_span[0] * sr)), int(round(dlg_span[1] * sr))
        dt = t[d0:d1] - dlg_span[0]
        dry = 0.05 * np.sin(2.0 * math.pi * 440.0 * dt)
        wet_side = 0.025 * np.sin(2.0 * math.pi * 440.0 * dt + 1.1)
        mix[d0:d1, 0] += dry + wet_side
        mix[d0:d1, 1] += dry - wet_side

        # High-frequency light_prop foley (1200 Hz chime, zero sub-bass energy).
        f0, f1 = int(round(foley_span[0] * sr)), int(round(foley_span[1] * sr))
        chime = 0.06 * np.sin(2.0 * math.pi * 1200.0 * (t[f0:f1] - foley_span[0]))
        mix[f0:f1, 0] += chime
        mix[f0:f1, 1] += chime

        cut_rep = audit_cut_audio_continuity(
            mix, sr, plan["cut_times_s"],
            allow_intentional_ma_cuts=env_pack["allow_intentional_ma_cuts"],
        )
        self.assertTrue(cut_rep["passed"], msg=str(cut_rep))
        grav_rep = audit_audio_gravity_and_space(
            mix, sr,
            prop_mass_spans=[{"label": "cup_clink", "start_s": foley_span[0], "end_s": foley_span[1], "mass_class": "light_prop"}],
            dialogue_spans_s=[dlg_span],
            require_room_reverb=True,
            min_dialogue_stereo_reverb_db=-18.0,
        )
        self.assertTrue(grav_rep["passed"], msg=str(grav_rep))

    def test_input_forms_shots_and_direct_sequence(self) -> None:
        shots_map = {"shots": [{"id": "A", "duration_s": 2.0}, {"id": "B", "duration_s": 3.0}]}
        p1 = build_comedy_audio_mix_plan(shots_map, has_bgm_bed=False, tail_fade_s=0.8)
        p2 = build_comedy_audio_mix_plan(shots_map["shots"], has_bgm_bed=False, tail_fade_s=0.8)
        self.assertTrue(p1["validation"]["passed"])
        self.assertTrue(p2["validation"]["passed"])
        self.assertEqual(p1["cut_times_s"], [2.0])
        self.assertEqual(p2["total_duration_s"], 5.0)

    def test_empirical_chibi_static_thor_v2_manifest_round_trip(self) -> None:
        if not V2_MANIFEST.is_file():
            self.skipTest("chibi-static-thor-v2 edit_manifest.json not present locally")
        manifest = json.loads(V2_MANIFEST.read_text(encoding="utf-8"))
        plan = build_comedy_audio_mix_plan(
            manifest,
            has_bgm_bed=True,
            bgm_bpm=132.0,
            bgm_target_dbfs=-26.0,
            bgm_hpf_hz=128.0,
            vocal_carve_hz=1350.0,
            vocal_carve_db=-3.5,
            ma_drops=[
                MaDropPocketSpec("ma_1_post_zap_stun", 5.05, 5.75, duck_db=-24.0, ramp_ms=35.0, reason="post_zap_stun"),
                MaDropPocketSpec("ma_2_fridge_deadpan", 14.70, 15.65, duck_db=-22.0, ramp_ms=40.0, reason="fridge_deadpan"),
            ],
            jl_bridges=[
                JlCutBridgeSpec(5, bridge_kind="j_cut", offset_s=0.25, label="s06_line_jcut"),
            ],
            foley_cues=[
                FoleyMassCueSpec("slipper_squeak", 5.35, 5.95, mass_class="light_prop"),
                FoleyMassCueSpec("fridge_impact", 11.80, 12.25, mass_class="heavy_impact"),
            ],
            dialogue_spans_s=[(1.2, 1.9), (15.7, 16.5)],
            tail_fade_s=1.2,
            target_lufs=-18.5,
            target_lra_min_lu=9.0,
            max_true_peak_dbtp=-1.6,
        )
        self.assertTrue(plan["validation"]["passed"], msg=str(plan["validation"]))
        self.assertEqual(plan["segment_count"], 7)
        self.assertEqual(len(plan["cut_times_s"]), 6)
        self.assertIn(0, plan["validation"]["allow_intentional_ma_cuts"])
        env_pack = synthesize_bgm_ducking_envelope(plan, sr=48000)
        self.assertEqual(env_pack["envelope"].dtype, np.float32)
        self.assertEqual(float(env_pack["envelope"][-1]), 0.0)


class TestComedyMixValidationFailClosed(unittest.TestCase):
    def test_all_domain_defect_codes(self) -> None:
        base = _baseline_plan()

        cases: list[tuple[str, dict[str, object]]] = [
            ("invalid_cut_times", {**base, "cut_times_s": [0.0, 5.0, 4.0]}),
            ("invalid_cut_times", {**base, "cut_times_s": [4.0, 5.0, 10.0]}),
            ("missing_bgm_glue_for_multicut", {**base, "has_bgm_bed": False}),
            ("bgm_level_out_of_range", {**base, "bgm_target_dbfs": -40.0}),
            ("bgm_level_out_of_range", {**base, "bgm_target_dbfs": -10.0}),
            ("bgm_level_out_of_range", {**base, "bgm_hpf_hz": 60.0}),
            ("bgm_level_out_of_range", {**base, "vocal_carve_db": 1.5}),
            ("bgm_level_out_of_range", {**base, "vocal_carve_hz": 0.0}),
            ("ma_drop_out_of_bounds", {**base, "ma_drops": [{"pocket_id": "a", "start_s": -0.1, "end_s": 0.5}]}),
            ("ma_drop_out_of_bounds", {**base, "ma_drops": [{"pocket_id": "a", "start_s": 2.0, "end_s": 2.1}]}),
            ("ma_drop_out_of_bounds", {**base, "ma_drops": [{"pocket_id": "a", "start_s": 2.0, "end_s": 4.5}]}),
            ("ma_drop_out_of_bounds", {**base, "ma_drops": [{"pocket_id": "a", "start_s": 2.0, "end_s": 2.5, "duck_db": -6.0}]}),
            ("ma_drop_out_of_bounds", {**base, "ma_drops": [{"pocket_id": "a", "start_s": 2.0, "end_s": 2.5, "ramp_ms": 2.0}]}),
            ("ma_drop_out_of_bounds", {**base, "ma_drops": [{"pocket_id": "a", "start_s": 2.0, "end_s": 2.2, "ramp_ms": 150.0}]}),
            (
                "ma_drop_duplicate_id",
                {
                    **base,
                    "ma_drops": [
                        {"pocket_id": "dup", "start_s": 1.0, "end_s": 1.5},
                        {"pocket_id": " dup ", "start_s": 3.0, "end_s": 3.5},
                    ],
                },
            ),
            (
                "ma_drop_overlap",
                {
                    **base,
                    "ma_drops": [
                        {"pocket_id": "a", "start_s": 1.0, "end_s": 2.0},
                        {"pocket_id": "b", "start_s": 1.8, "end_s": 2.6},
                    ],
                },
            ),
            (
                "excessive_ma_drop_ratio",
                {
                    **base,
                    "ma_drops": [
                        {"pocket_id": "a", "start_s": 0.5, "end_s": 2.5},
                        {"pocket_id": "b", "start_s": 3.0, "end_s": 5.0},
                    ],
                },
            ),
            ("jl_bridge_unanchored", {**base, "jl_bridges": [{"cut_index": 0, "cut_time_s": 4.0, "bridge_kind": "x_cut", "offset_s": 0.2}]}),
            ("jl_bridge_unanchored", {**base, "jl_bridges": [{"cut_index": 9, "cut_time_s": 4.0, "bridge_kind": "j_cut", "offset_s": 0.2}]}),
            ("jl_bridge_unanchored", {**base, "jl_bridges": [{"cut_index": 0, "cut_time_s": 4.2, "bridge_kind": "j_cut", "offset_s": 0.2}]}),
            ("jl_bridge_unanchored", {**base, "jl_bridges": [{"cut_index": 0, "cut_time_s": 4.0, "bridge_kind": "j_cut", "offset_s": 0.02}]}),
            ("jl_bridge_unanchored", {**base, "jl_bridges": [{"cut_index": 0, "cut_time_s": 4.0, "bridge_kind": "j_cut", "offset_s": 0.90}]}),
            (
                "jl_bridge_unanchored",
                {**base, "cut_times_s": [0.1, 4.0, 9.9], "jl_bridges": [{"cut_index": 0, "cut_time_s": 0.1, "bridge_kind": "j_cut", "offset_s": 0.25}]},
            ),
            (
                "jl_bridge_unanchored",
                {**base, "cut_times_s": [0.1, 4.0, 9.9], "jl_bridges": [{"cut_index": 2, "cut_time_s": 9.9, "bridge_kind": "l_cut", "offset_s": 0.25}]},
            ),
            ("foley_mass_hpf_violation", {**base, "foley_cues": [{"label": "x", "start_s": 1.0, "end_s": 1.5, "mass_class": "feather", "hpf_hz": 300.0}]}),
            ("foley_mass_hpf_violation", {**base, "foley_cues": [{"label": "x", "start_s": 1.0, "end_s": 12.0, "mass_class": "light_prop", "hpf_hz": 300.0}]}),
            ("foley_mass_hpf_violation", {**base, "foley_cues": [{"label": "x", "start_s": 1.0, "end_s": 1.5, "mass_class": "light_prop", "hpf_hz": 120.0}]}),
            ("dialogue_span_out_of_bounds", {**base, "dialogue_spans_s": [[-0.2, 1.0]]}),
            ("dialogue_span_out_of_bounds", {**base, "dialogue_spans_s": [[2.0, 2.0]]}),
            ("dialogue_span_out_of_bounds", {**base, "dialogue_spans_s": [[8.0, 10.5]]}),
            ("tail_fade_out_of_range", {**base, "tail_fade_s": 0.1}),
            ("tail_fade_out_of_range", {**base, "tail_fade_s": 6.0}),
            ("dry_mono_dialogue_risk", {**base, "require_stereo_room_reverb": False}),
            ("dry_mono_dialogue_risk", {**base, "min_dialogue_stereo_reverb_db": -28.0}),
            ("loudness_target_out_of_range", {**base, "max_true_peak_dbtp": -0.5}),
            ("loudness_target_out_of_range", {**base, "target_lufs": -10.0}),
            ("loudness_target_out_of_range", {**base, "target_lufs": -26.0}),
        ]
        for expected_code, payload in cases:
            with self.subTest(expected=expected_code, payload=payload):
                rep = validate_comedy_audio_mix_plan(payload)
                self.assertFalse(rep["passed"])
                self.assertIn(expected_code, rep["defects"])
                with self.assertRaises(ValueError):
                    synthesize_bgm_ducking_envelope(payload, sr=8000)

    def test_structural_rejections_bool_nan_inf(self) -> None:
        base = _baseline_plan()
        for bad in (
            "not-a-mapping",
            {**base, "total_duration_s": True},
            {**base, "total_duration_s": float("nan")},
            {**base, "total_duration_s": float("inf")},
            {**base, "has_bgm_bed": 1},
            {**base, "cut_times_s": [False]},
            {**base, "ma_drops": [{"pocket_id": "", "start_s": 1.0, "end_s": 1.5}]},
            {**base, "jl_bridges": [{"cut_index": True, "bridge_kind": "j_cut", "offset_s": 0.2}]},
            {**base, "dialogue_spans_s": [[1.0, float("nan")]]},
        ):
            with self.assertRaises(ValueError):
                validate_comedy_audio_mix_plan(bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            build_comedy_audio_mix_plan({"timeline": [{"duration_s": True}]})
        with self.assertRaises(ValueError):
            build_comedy_audio_mix_plan({"timeline": [{"duration_s": float("nan")}]})
        with self.assertRaises(ValueError):
            synthesize_bgm_ducking_envelope(base, sr=True)  # type: ignore[arg-type]


class TestOpenKomaQaAudioMixCLI(unittest.TestCase):
    def _run_qa(self, path: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(REPO_ROOT / "scripts" / "open_koma_qa.py"), "--audio-mix", str(path), "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_pass_defect_bom_crlf_pii(self) -> None:
        good = _baseline_plan()
        bad = {**good, "max_true_peak_dbtp": -0.2}
        pii_token = "C:/" + "Users" + "/example_user/audio/mix.wav"
        pii = {**good, "ma_drops": [{"pocket_id": "ma_1", "start_s": 3.6, "end_s": 4.4, "reason": pii_token}]}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_ok = td_p / "ok.json"
            p_bad = td_p / "bad.json"
            p_bom = td_p / "bom.json"
            p_crlf = td_p / "crlf.json"
            p_pii = td_p / "pii.json"

            ok_text = json.dumps(good, ensure_ascii=False, allow_nan=False) + "\n"
            p_ok.write_text(ok_text, encoding="utf-8", newline="\n")
            p_bad.write_text(json.dumps(bad, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            p_bom.write_bytes(b"\xef\xbb\xbf" + ok_text.encode("utf-8"))
            p_crlf.write_bytes(ok_text.replace("\n", "\r\n").encode("utf-8"))
            p_pii.write_text(json.dumps(pii, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

            r_ok = self._run_qa(p_ok)
            self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
            self.assertTrue(json.loads(r_ok.stdout)["passed"])

            for p in (p_bad, p_bom, p_crlf, p_pii):
                res = self._run_qa(p)
                self.assertEqual(res.returncode, 1, msg=f"expected exit 1 for {p.name}: {res.stdout}")
                self.assertFalse(json.loads(res.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
