"""Offline CPU tests for real-anime acting grammar, sub-shots, locks & cadence targets."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from koma_h3.wish_brain._acting_grammar_data import (
    ATOMIC_SUBSHOT_S_RANGE,
    EFF_DPS_TARGET_BAND,
    MAX_UNBROKEN_AI_SHOT_S,
    MICRO_ACTING_BEAT_LIBRARY,
    REAL_ANIME_GT_TARGETS,
)
from koma_h3.wish_brain._acting_grammar_ops import (
    build_lighting_and_trait_lock_directive,
    build_multiview_anchor_spec,
    build_silence_stinger_spec,
    check_impact_frame_budget,
    decompose_atomic_subshots,
    enrich_prompt_with_acting_grammar,
    evaluate_cadence_against_gt,
)
from koma_h3.wish_brain.cast_world_vault import CastWorldVault


class TestAnimeActingGrammar(unittest.TestCase):
    def test_gt_targets_exact_forensics(self) -> None:
        self.assertEqual(REAL_ANIME_GT_TARGETS["Hyouka"]["on2s_pct"], 59.68)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Hyouka"]["tome_hold_pct"], 20.27)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Hyouka"]["eff_dps"], 11.36)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Hyouka"]["flat_region_pct"], 87.20)

        self.assertEqual(REAL_ANIME_GT_TARGETS["Yofukashi"]["on3s_pct"], 74.38)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Yofukashi"]["eff_dps"], 10.89)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Yofukashi"]["flat_region_pct"], 89.06)

        self.assertEqual(REAL_ANIME_GT_TARGETS["Watanare"]["median_shot_s"], 2.5)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Watanare"]["eff_dps"], 11.65)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Watanare"]["flat_region_pct"], 90.97)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Watanare"]["line_thickness_px"], 2.11)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Watanare"]["j_cut_pct"], 39.53)
        self.assertEqual(REAL_ANIME_GT_TARGETS["Watanare"]["l_cut_pct"], 46.90)

        self.assertEqual(REAL_ANIME_GT_TARGETS["BV1eCCtzfEnS"]["shot_count"], 65)
        self.assertEqual(REAL_ANIME_GT_TARGETS["BV1eCCtzfEnS"]["median_shot_s"], 1.33)
        self.assertEqual(REAL_ANIME_GT_TARGETS["BV1eCCtzfEnS"]["eff_dps"], 13.36)
        self.assertEqual(REAL_ANIME_GT_TARGETS["BV1eCCtzfEnS"]["dynamic_range_db"], 34.7)
        self.assertEqual(REAL_ANIME_GT_TARGETS["BV1eCCtzfEnS"]["silent_below_m45db_pct"], 10.9)

        ts = REAL_ANIME_GT_TARGETS["BV1TsUHzjE4g"]
        self.assertEqual(ts["shot_count"], 194)
        self.assertEqual(ts["median_shot_s"], 2.0)
        self.assertEqual(ts["mean_shot_s"], 2.83)
        self.assertEqual(ts["eff_dps"], 6.79)
        self.assertEqual(ts["hold4plus_pct"], 71.53)
        self.assertEqual(ts["dynamic_range_db"], 20.61)
        self.assertEqual(ts["silent_below_m45db_pct"], 2.24)
        self.assertEqual(ts["true_bimodal_bw_impact_frames"], 2)
        self.assertEqual(ts["source_ref"], "bv1tsuhzje4g_forensics")

        for name, data in REAL_ANIME_GT_TARGETS.items():
            self.assertEqual(data["license_guard"], "ideas_only_do_not_copy", name)

    def test_atomic_subshots_and_listener_relay(self) -> None:
        for block_dur in (5.167, 7.292, 8.0, 10.125, 11.542):
            subs = decompose_atomic_subshots(
                block_dur,
                block_id="block_01",
                primary_speaker="akira_demo",
                secondary_listener="ren_demo",
                role="interrupt_hook",
                emotion="restrained_tension",
            )
            self.assertGreaterEqual(len(subs), 3)
            self.assertAlmostEqual(sum(s.duration_s for s in subs), block_dur, places=3)
            roles = {s.reaction_relay_role for s in subs}
            self.assertIn("listener_uke_reaction", roles)
            for ss in subs:
                self.assertGreaterEqual(ss.duration_s, ATOMIC_SUBSHOT_S_RANGE[0] - 0.05)
                self.assertLessEqual(ss.duration_s, ATOMIC_SUBSHOT_S_RANGE[1] + 0.05)
                self.assertLess(ss.duration_s, MAX_UNBROKEN_AI_SHOT_S)
                self.assertTrue(ss.uses_cutoff_token)

    def test_kyoani_micro_beats_and_silence_stinger(self) -> None:
        for key in (
            "eye_lead",
            "blink_bridge",
            "hair_lag",
            "prop_inertia",
            "tokako_bokeh",
            "post_title_silence_stinger",
        ):
            self.assertIn(key, MICRO_ACTING_BEAT_LIBRARY)
            self.assertTrue(MICRO_ACTING_BEAT_LIBRARY[key]["prompt_cue"])

        stinger = build_silence_stinger_spec(pause_duration_s=0.1, max_dbfs=-20.0)
        self.assertGreaterEqual(stinger.pause_duration_s, 0.3)
        self.assertLessEqual(stinger.pause_duration_s, 0.6)
        self.assertLessEqual(stinger.max_dbfs, -45.0)

    def test_lighting_lock_tear_mole_and_prompt_enrichment(self) -> None:
        vault = CastWorldVault(seed_defaults=True)
        anchors = vault.resolve_cast(["akira_demo", "ren_demo"], include_worlds=True)
        locks = build_lighting_and_trait_lock_directive(anchors=anchors, border_luma_ceiling=215.0)
        self.assertIn("tear mole", locks["tear_mole_and_trait_lock"].lower())
        self.assertIn(
            "3 thin silver horizontal rectangular hairpins stacked diagonally above her left ear (viewer's right)",
            locks["tear_mole_and_trait_lock"].lower(),
        )
        self.assertIn("shadow", locks["lighting_lock"].lower())
        self.assertIn("215", locks["lighting_lock"])
        self.assertIn("frozen cardboard", locks["listener_reaction_lock"].lower())

        subs = decompose_atomic_subshots(8.0, role="interrupt_hook")
        rendered = enrich_prompt_with_acting_grammar(
            subs,
            focal_length_mm=28,
            framing="off-axis two-shot",
            cadence_note="on-2s limited cel",
            speaker_id="akira_demo",
            dialogue_zh="东南风，顺手挡一下。",
            emotion="calm",
            acting_mode="mode2_expressive_tts_addguide",
            acting_engine="CosyVoice3",
            lock_directives=locks,
            transition_out="match_cut",
        )
        self.assertIn("[consistency_locks]", rendered)
        self.assertEqual(rendered.count("<|cutoff|>"), len(subs))
        self.assertIn("<d>[akira_demo] 东南风，顺手挡一下。</d>", rendered)
        self.assertIn("listener_uke_reaction", rendered)

    def test_cadence_band_evaluation(self) -> None:
        self.assertEqual(EFF_DPS_TARGET_BAND, (10.9, 13.4))
        ok_res = evaluate_cadence_against_gt(11.65, target_ref="Watanare")
        self.assertTrue(ok_res["in_real_anime_band"])
        bad_fast = evaluate_cadence_against_gt(24.0, target_ref="Hyouka")
        self.assertFalse(bad_fast["in_real_anime_band"])
        bad_slow = evaluate_cadence_against_gt(2.0, target_ref="Yofukashi")
        self.assertFalse(bad_slow["in_real_anime_band"])

    def test_multiview_anchor_spec_and_impact_budget(self) -> None:
        mv = build_multiview_anchor_spec(
            sheet_id="mv_rain_01",
            character_tiles=("front", "three_quarter", "side_profile"),
            scene_lighting_tiles=("rain_station_demo_key",),
            target_mode="ref2va",
            trim_head_frames=6,
            trim_tail_frames=4,
        )
        self.assertEqual(mv.layout_grid, "2x2")
        self.assertEqual(mv.trim_head_frames, 6)
        self.assertEqual(mv.trim_tail_frames, 4)
        self.assertEqual(mv.license_guard, "ideas_only_do_not_copy")
        self.assertEqual(mv.to_dict()["target_mode"], "ref2va")

        ok = check_impact_frame_budget(1, climax_beats=1, max_bursts_per_climax=1)
        self.assertTrue(ok["valid"])
        spam = check_impact_frame_budget(3, climax_beats=1, max_bursts_per_climax=1)
        self.assertFalse(spam["valid"])
        self.assertIn("impact_frame_spam", spam["reason"])

    def test_zero_torch_in_fresh_subprocess(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(STUDIO_ROOT)!r}); "
            "import koma_h3.wish_brain._acting_grammar_ops; "
            "assert 'torch' not in sys.modules; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
