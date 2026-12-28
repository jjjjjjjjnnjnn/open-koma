# SPDX-License-Identifier: Apache-2.0
"""Offline CPU-only tests for v0.6.1 tome holds, beat-synced MV cuts, production bundle preflight, and beat_pop_mv_v1."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from koma_h3.v3 import (
    BeatCutSlotSpec,
    ImpactHitstopSpec,
    MaDropPocketSpec,
    TomeHoldSpec,
    audit_edit_timeline_continuity,
    audit_production_bundle_preflight,
    audit_tome_and_hitstop_craft,
    build_comedy_audio_mix_plan,
    build_production_bundle,
    plan_beat_synced_mv_cuts,
    plan_chained_h3_windows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BEAT_PRESET = REPO_ROOT / "presets" / "beat_pop_mv_v1" / "preset.json"
QA_SCRIPT = REPO_ROOT / "scripts" / "open_koma_qa.py"


def _sample_ledger() -> dict[str, object]:
    return {
        "floorplan": {"corridor": {"practical_light_side": "screen-left"}},
        "screen_axis": {"chase_dir": "RIGHT -> LEFT"},
        "prop_ledger": {"mic": {"allowed_scenes": ["corridor"], "forbidden_scenes": ["roof"]}},
        "banned_base_refs": ["poison_ref.png"],
    }


def _run_qa(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(QA_SCRIPT), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


class TestZeroHeavyImports(unittest.TestCase):
    def test_new_modules_pure_stdlib_at_import(self) -> None:
        code = (
            "import sys;"
            "import koma_h3.v3.design.tome_and_beat_cut;"
            "import koma_h3.v3.qa.production_preflight;"
            "import benchmarks.koma_bench.v061_fixtures;"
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


class TestBeatSyncedMVCuts(unittest.TestCase):
    def test_150_bpm_alternating_modes_variable_cv_and_wcag(self) -> None:
        res = plan_beat_synced_mv_cuts(
            150.0, 16.0, fps=24,
            beats_per_cut_pattern=(1.0, 2.0, 4.0, 2.0),
            visual_modes=("dark_corridor", "pop_graphic"),
            impact_beats=(4.0, 8.0, 12.0),
            flash_frames_per_impact=2,
            backend_id="wan22_ti2v_5b",
        )
        self.assertTrue(res["passed"], msg=str(res))
        self.assertGreater(res["duration_cv"], 0.35)
        modes = [s["visual_mode"] for s in res["slots"]]
        for a, b in zip(modes, modes[1:]):
            self.assertNotEqual(a, b)
        self.assertTrue(all(isinstance(BeatCutSlotSpec(**s), BeatCutSlotSpec) for s in res["slots"]))
        tl_audit = audit_edit_timeline_continuity(res["timeline"])
        self.assertTrue(tl_audit["passed"], msg=str(tl_audit))

        # WCAG flash violation: 4 impacts inside 1.0s at 150 BPM (2.5 beats/s).
        bad_wcag = plan_beat_synced_mv_cuts(
            150.0, 8.0, fps=24,
            impact_beats=(1.0, 1.4, 1.8, 2.2),
            flash_frames_per_impact=2,
        )
        self.assertFalse(bad_wcag["passed"])
        self.assertIn("wcag_flash_rate_violation", bad_wcag["defects"])

        # Reject bool/NaN/out-of-range BPM/flash frames, tiny pattern, and short total_duration_s.
        for kw in (
            {"bpm": True, "total_duration_s": 8.0},
            {"bpm": 20.0, "total_duration_s": 8.0},
            {"bpm": float("nan"), "total_duration_s": 8.0},
            {"bpm": 150.0, "total_duration_s": 0.0},
            {"bpm": 150.0, "total_duration_s": 0.1, "min_cut_frames": 8},
            {"bpm": 150.0, "total_duration_s": 8.0, "beats_per_cut_pattern": (1e-12,)},
            {"bpm": 150.0, "total_duration_s": 8.0, "fps": 60},
            {"bpm": 150.0, "total_duration_s": 8.0, "flash_frames_per_impact": 5},
        ):
            with self.assertRaises(ValueError):
                plan_beat_synced_mv_cuts(**kw)  # type: ignore[arg-type]


class TestTomeAndHitstopCraft(unittest.TestCase):
    def test_tome_hold_dead_hold_hitstop_and_wcag(self) -> None:
        # 40 frames => 39 transitions.
        d = np.full(39, 5.0, dtype=np.float64)
        d[2:9] = 0.1  # planned tome hold [2, 10) => 8f (0.20 of 40f, in [0.12, 0.40])
        d[18] = 22.0  # impact contact spike
        d[19:21] = 2.0  # 2f flash
        d[21:24] = 0.1  # 4f hitstop [21, 25)
        d[24:28] = 7.0  # recoil [25, 29)
        tomes = [TomeHoldSpec("t_comic", 2, 8)]
        hits = [ImpactHitstopSpec("imp_1", 19, flash_frames=2, hitstop_frames=4, recoil_frames=4)]
        ok = audit_tome_and_hitstop_craft(d, fps=24, planned_tome_holds=tomes, planned_hitstops=hits)
        self.assertTrue(ok["passed"], msg=str(ok))
        self.assertEqual(ok["tome_ratio_status"], "in_band")
        self.assertGreaterEqual(ok["extended_hold_ratio"], 0.12)
        self.assertLessEqual(ok["extended_hold_ratio"], 0.40)

        # Drifting hold fails tome_hold_not_held.
        d_drift = d.copy()
        d_drift[3:7] = 4.0
        r_drift = audit_tome_and_hitstop_craft(d_drift, fps=24, planned_tome_holds=tomes)
        self.assertFalse(r_drift["passed"])
        self.assertIn("tome_hold_not_held", r_drift["defects"])

        # Unplanned 10f freeze fails unplanned_dead_hold_freeze.
        d_dead = d.copy()
        d_dead[28:37] = 0.1  # 10f unplanned freeze [28, 38)
        r_dead = audit_tome_and_hitstop_craft(d_dead, fps=24, planned_tome_holds=tomes, planned_hitstops=hits)
        self.assertFalse(r_dead["passed"])
        self.assertIn("unplanned_dead_hold_freeze", r_dead["defects"])

        # Missing spike, unheld hitstop, missing recoil.
        d_bad_imp = d.copy()
        d_bad_imp[18] = 1.0
        d_bad_imp[21:24] = 4.0
        d_bad_imp[24:28] = 0.2
        r_bad = audit_tome_and_hitstop_craft(d_bad_imp, fps=24, planned_tome_holds=tomes, planned_hitstops=hits)
        for code in ("impact_missing_contact_spike", "impact_hitstop_not_held", "impact_missing_recoil"):
            self.assertIn(code, r_bad["defects"])

        # 4 impacts inside 24 frames triggers wcag_flash_rate_violation.
        d_big = np.full(80, 18.0, dtype=np.float64)
        wcag_hits = [ImpactHitstopSpec(f"i{k}", 2 + k * 6, flash_frames=2, hitstop_frames=2, recoil_frames=2) for k in range(4)]
        r_wcag = audit_tome_and_hitstop_craft(d_big, fps=24, planned_hitstops=wcag_hits)
        self.assertFalse(r_wcag["passed"])
        self.assertIn("wcag_flash_rate_violation", r_wcag["defects"])

        # Duplicate ImpactHitstopSpec at identical contact_frame=5 does NOT count as 4 flashes.
        dup_hits = [ImpactHitstopSpec(f"dup_{k}", 5, flash_frames=2, hitstop_frames=2, recoil_frames=2) for k in range(4)]
        r_dup = audit_tome_and_hitstop_craft(d_big, fps=24, planned_hitstops=dup_hits)
        self.assertNotIn("wcag_flash_rate_violation", r_dup["defects"])

        # Mixed bool list rejected before np.asarray coercion.
        with self.assertRaises(ValueError):
            audit_tome_and_hitstop_craft([True, 1.0, 2.0, 3.0])

        # Single spike inside hitstop window [100.0, 0.1, 0.1] triggers impact_hitstop_not_held.
        d_spike_hs = d.copy()
        d_spike_hs[21] = 100.0
        d_spike_hs[22] = 0.1
        d_spike_hs[23] = 0.1
        r_sp = audit_tome_and_hitstop_craft(d_spike_hs, fps=24, planned_tome_holds=tomes, planned_hitstops=hits)
        self.assertIn("impact_hitstop_not_held", r_sp["defects"])


class TestProductionBundleAndCLI(unittest.TestCase):
    def _build_bundle(self, backend_id: str = "wan22_ti2v_5b", license_policy: str = "apache_only", region: str = "") -> dict[str, object]:
        shots = [
            plan_chained_h3_windows("S01", 3.0, backend_id=backend_id, license_policy=license_policy, region=region, vram_gb=8.0),
            plan_chained_h3_windows("S02", 0.9, backend_id=backend_id, license_policy=license_policy, region=region, vram_gb=8.0),
            plan_chained_h3_windows("S03", 2.5, backend_id=backend_id, license_policy=license_policy, region=region, vram_gb=8.0),
            plan_chained_h3_windows("S04", 2.8, backend_id=backend_id, license_policy=license_policy, region=region, vram_gb=8.0),
        ]
        # Build timeline durations matching chained shots + optional act break.
        tl = [
            {"id": s["shot_id"], "kind": "story_shot", "duration_s": s["total_duration_s"]}
            for s in shots
        ]
        mix = build_comedy_audio_mix_plan(
            tl,
            ma_drops=[MaDropPocketSpec("ma1", 2.6, 3.2, duck_db=-24.0, ramp_ms=30.0)],
            tail_fade_s=0.9,
        )
        stages = [
            {"stage_id": "bgm", "model_family": "acestep", "required_vram_gb": 4.0},
            {"stage_id": "vid", "model_family": "wan22", "required_vram_gb": 5.0},
        ]
        return build_production_bundle(
            "demo_bundle", shots,
            continuity_ledger=_sample_ledger(),
            audio_mix_plan=mix,
            session_stages=stages,
            apache_only=(license_policy == "apache_only"),
            region=region,
        )

    def test_bundle_roundtrip_cross_checks_and_cli(self) -> None:
        ok_b = self._build_bundle(backend_id="wan22_ti2v_5b", license_policy="apache_only")
        self.assertTrue(ok_b["preflight"]["passed"], msg=str(ok_b["preflight"]))
        json.dumps(ok_b, ensure_ascii=False, allow_nan=False)

        # Duration mismatch & cut-count mismatch.
        bad_dur = json.loads(json.dumps(ok_b, allow_nan=False))
        bad_dur["audio_mix_plan"]["total_duration_s"] += 2.0
        r_dur = audit_production_bundle_preflight(bad_dur)
        self.assertIn("bundle_audio_timeline_duration_mismatch", r_dur["cross_check_defects"])

        bad_cut = json.loads(json.dumps(ok_b, allow_nan=False))
        bad_cut["audio_mix_plan"]["cut_times_s"] = bad_cut["audio_mix_plan"]["cut_times_s"][:-1]
        r_cut = audit_production_bundle_preflight(bad_cut)
        self.assertIn("bundle_audio_cut_count_mismatch", r_cut["cross_check_defects"])

        # Port not closed.
        bad_port = json.loads(json.dumps(ok_b, allow_nan=False))
        bad_port["session_plan"]["exit_assertion"]["listen_port_closed"] = False
        r_port = audit_production_bundle_preflight(bad_port)
        self.assertIn("bundle_session_port_not_closed", r_port["cross_check_defects"])

        # --apache-only rejects minimax_h3_a2; empty region fails closed; explicit CN passes; EU fails closed.
        h3_b = self._build_bundle(backend_id="minimax_h3_a2", license_policy="regional_community_opt_in", region="CN")
        self.assertTrue(h3_b["preflight"]["passed"], msg=str(h3_b["preflight"]))
        self.assertEqual(h3_b["region"], "CN")
        h3_empty_reg = json.loads(json.dumps(h3_b, allow_nan=False))
        h3_empty_reg.pop("region", None)
        r_h3_empty = audit_production_bundle_preflight(h3_empty_reg, apache_only=False)
        self.assertFalse(r_h3_empty["passed"])
        self.assertIn("region_policy_violation:minimax_h3_a2", r_h3_empty["defects"])
        r_h3_ap = audit_production_bundle_preflight(h3_b, apache_only=True)
        self.assertFalse(r_h3_ap["passed"])
        self.assertIn("non_apache_backend:minimax_h3_a2", r_h3_ap["defects"])
        r_h3_eu = audit_production_bundle_preflight(h3_b, apache_only=False, region="EU")
        self.assertFalse(r_h3_eu["passed"])
        self.assertIn("region_policy_violation:minimax_h3_a2", r_h3_eu["defects"])
        h3_reg_b = json.loads(json.dumps(h3_b, allow_nan=False))
        h3_reg_b["region"] = "EU"
        self.assertIn("region_policy_violation:minimax_h3_a2", audit_production_bundle_preflight(h3_reg_b)["defects"])
        h3_shot_reg = json.loads(json.dumps(h3_b, allow_nan=False))
        h3_shot_reg["timeline"][0]["region"] = "EU"
        self.assertIn("region_policy_violation:minimax_h3_a2", audit_production_bundle_preflight(h3_shot_reg)["defects"])

        # Omitted cut_times_s on 2-shot bundle triggers bundle_audio_cut_count_mismatch.
        two_shot = {
            "timeline": [
                {"id": "A", "kind": "story_shot", "duration_s": 2.0, "origin": "local", "backend_id": "wan22_ti2v_5b", "render_source": "video_diffusion", "used_fallback": False},
                {"id": "B", "kind": "story_shot", "duration_s": 1.0, "origin": "local", "backend_id": "wan22_ti2v_5b", "render_source": "video_diffusion", "used_fallback": False},
            ],
            "continuity_ledger": _sample_ledger(),
            "audio_mix_plan": {"total_duration_s": 3.0, "tail_fade_s": 0.6},
        }
        self.assertIn("bundle_audio_cut_count_mismatch", audit_production_bundle_preflight(two_shot)["cross_check_defects"])

        # Mismatched cut timestamp ([1.0] vs expected [2.0]) triggers bundle_audio_cut_timestamp_mismatch.
        bad_ts = json.loads(json.dumps(two_shot, allow_nan=False))
        bad_ts["audio_mix_plan"]["cut_times_s"] = [1.0]
        self.assertIn("bundle_audio_cut_timestamp_mismatch", audit_production_bundle_preflight(bad_ts)["cross_check_defects"])

        # Animatic output_name flows through to audit_video_provenance.
        anim_b = json.loads(json.dumps(two_shot, allow_nan=False))
        anim_b["deliverable_kind"] = "animatic"
        anim_b["output_name"] = "preview_animatic.json"
        anim_b["audio_mix_plan"]["cut_times_s"] = [2.0]
        anim_b["timeline"][0]["render_source"] = "still_image_fallback"
        anim_b["timeline"][0]["used_fallback"] = True
        self.assertTrue(audit_production_bundle_preflight(anim_b)["passed"], msg=str(audit_production_bundle_preflight(anim_b)))

        # CLI checks for --bundle and beat_pop_mv_v1 preset.
        p_res = _run_qa("--preset", str(BEAT_PRESET), "--apache-only", "--json")
        self.assertEqual(p_res.returncode, 0, msg=p_res.stdout + p_res.stderr)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ok_txt = json.dumps(ok_b, ensure_ascii=False, allow_nan=False) + "\n"
            p_ok = tdp / "ok.json"
            p_h3 = tdp / "h3.json"
            p_bad = tdp / "bad.json"
            p_bom = tdp / "bom.json"
            p_crlf = tdp / "crlf.json"
            p_pii = tdp / "pii.json"
            p_ok.write_text(ok_txt, encoding="utf-8", newline="\n")
            p_h3.write_text(json.dumps(h3_b, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            p_bad.write_text(json.dumps(bad_port, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            p_bom.write_bytes(b"\xef\xbb\xbf" + ok_txt.encode("utf-8"))
            p_crlf.write_bytes(ok_txt.replace("\n", "\r\n").encode("utf-8"))
            pii_b = json.loads(ok_txt)
            pii_b["project_id"] = "C:/" + "Users" + "/demo/proj"
            p_pii.write_text(json.dumps(pii_b, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

            self.assertEqual(_run_qa("--bundle", str(p_ok), "--apache-only", "--json").returncode, 0)
            self.assertEqual(_run_qa("--bundle", str(p_h3), "--region", "CN", "--json").returncode, 0)
            self.assertEqual(_run_qa("--bundle", str(p_h3), "--region", "EU", "--json").returncode, 1)
            for p in (p_h3, p_bad, p_bom, p_crlf, p_pii):
                self.assertEqual(_run_qa("--bundle", str(p), "--apache-only", "--json").returncode, 1, msg=p.name)

            # P0: enforce ALL present regions across CLI, bundle, and shot (no silent downgrade).
            p_shot_cn = tdp / "shot_cn.json"
            shot_cn = json.loads(json.dumps(h3_empty_reg, allow_nan=False))
            shot_cn["timeline"][0]["region"] = "CN"
            p_shot_cn.write_text(json.dumps(shot_cn, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            r_cli_eu = _run_qa("--bundle", str(p_shot_cn), "--region", "EU", "--json")
            self.assertEqual(r_cli_eu.returncode, 1)
            self.assertIn("bundle:region_policy_violation:minimax_h3_a2", json.loads(r_cli_eu.stdout)["checks"][0]["errors"])

            p_b_eu = tdp / "b_eu.json"
            b_eu = json.loads(json.dumps(h3_b, allow_nan=False))
            b_eu["region"] = "EU"
            p_b_eu.write_text(json.dumps(b_eu, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            r_cli_cn = _run_qa("--bundle", str(p_b_eu), "--region", "CN", "--json")
            self.assertEqual(r_cli_cn.returncode, 1)
            self.assertIn("bundle:region_policy_violation:minimax_h3_a2", json.loads(r_cli_cn.stdout)["checks"][0]["errors"])

            b_eu_s_cn = json.loads(json.dumps(b_eu, allow_nan=False))
            b_eu_s_cn["timeline"][0]["region"] = "CN"
            r_b_eu_s_cn = audit_production_bundle_preflight(b_eu_s_cn)
            self.assertFalse(r_b_eu_s_cn["passed"])
            self.assertIn("region_policy_violation:minimax_h3_a2", r_b_eu_s_cn["defects"])

            # P0/P1: reject control chars, whitespace-only, and non-string regions everywhere.
            for bad_r in ("CN\n", "   "):
                self.assertEqual(_run_qa("--bundle", str(p_h3), "--region", bad_r, "--json").returncode, 1)
                bad_br = json.loads(json.dumps(h3_b, allow_nan=False))
                bad_br["region"] = bad_r
                self.assertFalse(audit_production_bundle_preflight(bad_br)["passed"])
                bad_sr = json.loads(json.dumps(h3_b, allow_nan=False))
                bad_sr["timeline"][0]["region"] = bad_r
                self.assertFalse(audit_production_bundle_preflight(bad_sr)["passed"])
                with self.assertRaises(ValueError):
                    self._build_bundle(backend_id="wan22_ti2v_5b", license_policy="apache_only", region=bad_r)
            for bad_type in (123, True):
                bad_bt = json.loads(json.dumps(h3_b, allow_nan=False))
                bad_bt["region"] = bad_type
                self.assertFalse(audit_production_bundle_preflight(bad_bt)["passed"])
                bad_st = json.loads(json.dumps(h3_b, allow_nan=False))
                bad_st["timeline"][0]["region"] = bad_type
                self.assertFalse(audit_production_bundle_preflight(bad_st)["passed"])
            for bad_build_r in (123, True, None):
                with self.assertRaises(ValueError):
                    self._build_bundle(backend_id="wan22_ti2v_5b", license_policy="apache_only", region=bad_build_r)  # type: ignore[arg-type]

            # P1: normalization stored in build_production_bundle ("cn" -> "CN", "DE" -> "EU" fail-closed for H3).
            norm_cn = self._build_bundle(backend_id="minimax_h3_a2", license_policy="regional_community_opt_in", region="cn")
            self.assertEqual(norm_cn["region"], "CN")
            self.assertTrue(norm_cn["preflight"]["passed"])
            norm_de = self._build_bundle(backend_id="wan22_ti2v_5b", license_policy="apache_only", region="DE")
            self.assertEqual(norm_de["region"], "EU")
            with self.assertRaises(PermissionError):
                self._build_bundle(backend_id="minimax_h3_a2", license_policy="regional_community_opt_in", region="DE")


if __name__ == "__main__":
    unittest.main()
