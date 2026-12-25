"""v2.1 Track A tests: ViralPacingContract, ShotDirector hook/scales & StoryRoom polarity."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from koma_h3.wish_brain._acting_grammar_data import CLEAN_UNADORNED_SIGNAGE_GUARD
from koma_h3.wish_brain._acting_grammar_ops import (
    ViralPacingContract,
    audit_viral_pacing_contract,
    strip_static_camera_locks,
)
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._shot_director_planner import plan_directorial_shots
from koma_h3.wish_brain._story_room_runner import audit_emotional_polarity_shift, run_story_room


class TestV21ViralPacing(unittest.TestCase):
    def test_viral_pacing_contract_strips_static_locks_and_injects_guard(self) -> None:
        c = ViralPacingContract()
        self.assertEqual(c.hook_window_s, (0.0, 2.0))
        self.assertEqual(c.shot_dur_range_s, (1.3, 2.4))
        self.assertEqual(c.min_shots_per_15s, 6)
        cleaned, hits = strip_static_camera_locks("Locked camera on ramen counter, static tripod shot")
        self.assertEqual(len(hits), 2)
        self.assertNotIn("locked camera", cleaned.lower())
        self.assertNotIn("static tripod shot", cleaned.lower())
        self.assertIn(CLEAN_UNADORNED_SIGNAGE_GUARD, cleaned)

        good_shots = [
            {"duration_s": 1.8, "prompt": "brisk push-in slam bowl"},
            {"duration_s": 2.0, "prompt": "whip-pan to rival eyes"},
            {"duration_s": 1.6, "prompt": "dolly-track chopsticks lift"},
            {"duration_s": 2.0, "prompt": "push-in whisper beat"},
            {"duration_s": 1.8, "prompt": "shoulder-shift reaction"},
            {"duration_s": 2.2, "prompt": "snap-zoom smirk payoff"},
            {"duration_s": 2.0, "prompt": "push-in punchline settle"},
        ]
        ok = audit_viral_pacing_contract(good_shots)
        self.assertTrue(ok["passed"], ok)
        self.assertTrue(ok["hook_ok"])
        json.dumps(ok, ensure_ascii=False, allow_nan=False)

        bad_shots = [
            {"duration_s": 4.2, "prompt": "locked steady camera staring"},
            {"duration_s": 4.0, "prompt": "static tripod shot"},
        ]
        bad = audit_viral_pacing_contract(bad_shots)
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["hook_ok"])
        self.assertTrue(bad["static_phrase_hits"])

    def test_shot_director_enforces_kinetic_hook_alternating_scales_and_signage(self) -> None:
        spec = parse_wish("做一个15秒日漫爆款深夜拉面馆识破谎言短片")
        script = run_story_room(spec, offline_story=True)
        shots = plan_directorial_shots(spec, script, is_flat_2d_style=True)
        self.assertGreaterEqual(len(shots), 2)
        self.assertNotIn(shots[0].camera_move_slug, ("locked-off-shot", "static", "freeze-frame"))
        for i in range(1, len(shots)):
            self.assertNotEqual(shots[i].shot_scale, shots[i - 1].shot_scale)
        for sh in shots:
            self.assertEqual(sh.clean_signage_guard, CLEAN_UNADORNED_SIGNAGE_GUARD)
        json.dumps([s.to_dict() for s in shots], ensure_ascii=False, allow_nan=False)

    def test_story_room_emotional_polarity_shift(self) -> None:
        spec = parse_wish("做一个15秒深夜拉面馆识破谎言反转短片")
        script = run_story_room(spec, offline_story=True)
        pol = audit_emotional_polarity_shift(script.dialogue_turns, script.beats)
        self.assertTrue(pol["passed"], pol)
        self.assertGreaterEqual(pol["shift_count"], 1)
        self.assertGreaterEqual(script.editorial_audit.emotional_polarity_shifts, 1)


if __name__ == "__main__":
    unittest.main()
