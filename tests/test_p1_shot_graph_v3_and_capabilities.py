# SPDX-License-Identifier: Apache-2.0
"""Phase 1 unit tests for ShotGraphV3 IR, capabilities registry, DAG sort, diff, and OTIO bridge."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

from koma_h3.ir.shot_graph import ShotGraph
from koma_h3.v3.ir import (
    STYLE_PRESETS,
    CanonicalAssetLock,
    DependencyEdgeV3,
    DiegeticSignageSpec,
    ShotGraphV3,
    ShotNodeV3,
    assert_backend_allowed,
    bridge_to_otio_shot_graph,
    diff_shot_graphs,
    lint_clean_visual_prompt,
    resolve_allowed_backends,
    snap_h3_frame_count,
    topological_render_order,
)

_HASH_A = hashlib.sha256(b"hero_a").hexdigest()
_HASH_P = hashlib.sha256(b"prop_seal").hexdigest()


def _make_assets() -> tuple[CanonicalAssetLock, ...]:
    return (
        CanonicalAssetLock("char_hero", "character", "Protagonist", "ink-painted traveler in cloak", _HASH_A),
        CanonicalAssetLock("prop_seal", "prop", "Jade Seal", "cracked jade stamp on cord", _HASH_P),
    )


def _make_graph(*, license_policy: str = "apache_only", region: str = "", backend: str = "wan22_ti2v_5b", rationale: str = "r1") -> ShotGraphV3:
    s1 = ShotNodeV3(
        shot_id="S01",
        beat_role="hook",
        frame_count=24,
        engine_tier="tier_1_code_only",
        backend_id="hyperframes_html",
        clean_visual_prompt="crisp calligraphic title slam over dark ink wash ground",
        cadence_mode="on_ones",
        callback_prop_id="prop_seal",
        director_rationale=rationale,
    )
    s2 = ShotNodeV3(
        shot_id="S02",
        beat_role="dialogue",
        frame_count=50,
        engine_tier="tier_4_pure_diffusion",
        backend_id=backend,
        clean_visual_prompt="traveler turns toward camera under cool moonlight, unmarked matte walls",
        has_dialogue=True,
        speaker_id="char_hero",
        dialogue_text="You dropped this.",
        audio_in_offset_ms=-250,
        audio_out_tail_ms=150,
        signage_overlays=(DiegeticSignageSpec("sg1", "OPEN", ((0.1, 0.1), (0.3, 0.1), (0.3, 0.2), (0.1, 0.2))),),
    )
    s3 = ShotNodeV3(
        shot_id="S03",
        beat_role="payoff",
        frame_count=30,
        engine_tier="tier_4_pure_diffusion",
        backend_id="liveportrait_silent",
        clean_visual_prompt="quiet close reaction holding the jade seal, calm closed mouth",
        cadence_mode="hold_ma",
        callback_prop_id="prop_seal",
    )
    return ShotGraphV3(
        graph_id="g_test_v3",
        title="Seal Test",
        wish_raw="short ink wash fable about a dropped jade seal",
        license_policy=license_policy,
        region=region,
        style_preset_id="ink_wash_shanhai",
        asset_vault=_make_assets(),
        shots=(s1, s2, s3),
        edges=(
            DependencyEdgeV3("S01", "S02", "last_frame"),
            DependencyEdgeV3("S01", "S03", "callback_prop"),
            DependencyEdgeV3("S02", "S03", "eye_trace"),
        ),
    )


class TestCapabilitiesAndV3IR(unittest.TestCase):
    def test_zero_heavy_top_level_imports(self) -> None:
        repo_root = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys, koma_h3.v3.ir; "
            "bad = [m for m in ('torch', 'cv2', 'scipy', 'PIL', 'onnxruntime', 'insightface') if m in sys.modules]; "
            "assert not bad, f'Heavy modules leaked: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_apache_only_and_region_blocks_minimax_h3(self) -> None:
        apache_allowed = resolve_allowed_backends(apache_only=True)
        self.assertNotIn("minimax_h3_a2", apache_allowed)
        self.assertNotIn("minimax_h3_a3", apache_allowed)
        self.assertIn("hyperframes_html", apache_allowed)
        self.assertIn("wan22_ti2v_5b", apache_allowed)
        self.assertIn("liveportrait_silent", apache_allowed)

        empty_region_allowed = resolve_allowed_backends(apache_only=False, region="")
        self.assertNotIn("minimax_h3_a2", empty_region_allowed)
        self.assertNotIn("minimax_h3_a3", empty_region_allowed)
        self.assertIn("wan22_ti2v_5b", empty_region_allowed)

        with self.assertRaises(PermissionError):
            assert_backend_allowed("minimax_h3_a2", "apache_only")
        with self.assertRaises(PermissionError):
            assert_backend_allowed("minimax_h3_a2", "regional_community_opt_in", "")
        for reg in ("EU", "DE", "UK", "US", "KR"):
            with self.assertRaises(PermissionError):
                assert_backend_allowed("minimax_h3_a3", "regional_community_opt_in", region=reg)
        cap = assert_backend_allowed("minimax_h3_a2", "regional_community_opt_in", region="SG")
        self.assertEqual(cap["license_class"], "community_opt_in")
        self.assertFalse(cap["requires_insightface"])
        with self.assertRaises(ValueError):
            assert_backend_allowed("nonexistent_backend", "apache_only")

    def test_h3_frame_snap_and_style_presets(self) -> None:
        self.assertEqual(snap_h3_frame_count(50), 56)
        self.assertEqual(snap_h3_frame_count(56), 56)
        self.assertEqual(snap_h3_frame_count(1), 22)
        g_h3 = _make_graph(license_policy="regional_community_opt_in", region="JP", backend="minimax_h3_a2")
        self.assertEqual(g_h3.shots[1].frame_count, 56)
        for pid in ("ink_wash_shanhai", "matte_cel_tv", "woodblock_fable", "modern_tv_cel"):
            self.assertIn(pid, STYLE_PRESETS)

    def test_fk_rejection_and_signage_isolation(self) -> None:
        with self.assertRaises(ValueError):
            DiegeticSignageSpec("sg_bad", "TEXT", ((0.0, 0.0), (0.2, 0.0), (0.2, 0.1), (0.0, 0.1)), prompt_isolated=False)
        with self.assertRaises(ValueError):
            ShotNodeV3("S01", "dlg", 24, "tier_4_pure_diffusion", "wan22_ti2v_5b", "hello", has_dialogue=True, speaker_id="")
        with self.assertRaises(ValueError):
            ShotGraphV3(
                graph_id="bad_fk",
                title="Bad FK",
                wish_raw="test",
                license_policy="apache_only",
                style_preset_id="matte_cel_tv",
                asset_vault=_make_assets(),
                shots=(ShotNodeV3("S01", "dlg", 24, "tier_4_pure_diffusion", "wan22_ti2v_5b", "clean framing", has_dialogue=True, speaker_id="unknown_char"),),
            )

    def test_prompt_lint_rejects_scaffold_and_duplicates(self) -> None:
        bad = "motivate cold_open (setup) via locked-off-shot, 光学谜题反转, plain wall, plain wall"
        issues = lint_clean_visual_prompt(bad)
        self.assertIn("scaffold_cold_open", issues)
        self.assertIn("scaffold_motivate", issues)
        self.assertIn("scaffold_locked_off_shot", issues)
        self.assertIn("meta_title_optical_reversal", issues)
        self.assertTrue(any(i.startswith("duplicate_clause:") for i in issues))
        with self.assertRaises(ValueError):
            ShotNodeV3("S01", "hook", 24, "tier_1_code_only", "hyperframes_html", bad)

    def test_dag_order_and_cycle_rejection(self) -> None:
        g = _make_graph()
        self.assertEqual(topological_render_order(g), ["S01", "S02", "S03"])
        with self.assertRaises(ValueError):
            ShotGraphV3(
                graph_id="cyc",
                title="Cycle",
                wish_raw="cycle test",
                license_policy="apache_only",
                style_preset_id="modern_tv_cel",
                shots=g.shots[:2],
                asset_vault=_make_assets(),
                edges=(DependencyEdgeV3("S01", "S02", "last_frame"), DependencyEdgeV3("S02", "S01", "eye_trace")),
            )

    def test_papercontract_diff_and_rfc8259_json(self) -> None:
        g1 = _make_graph(rationale="first wording")
        g2 = _make_graph(rationale="tweaked prose only")
        # Rationale tweaks must NOT change content_hash or trigger rerender.
        self.assertEqual(diff_shot_graphs(g1, g2), {"changed": [], "unchanged": ["S01", "S02", "S03"], "added": [], "removed": []})
        s3_mod = ShotNodeV3(
            shot_id="S03",
            beat_role="payoff",
            frame_count=36,
            engine_tier="tier_4_pure_diffusion",
            backend_id="liveportrait_silent",
            clean_visual_prompt="quiet close reaction holding the jade seal, calm closed mouth",
            cadence_mode="hold_ma",
            callback_prop_id="prop_seal",
        )
        g3 = ShotGraphV3(
            graph_id=g1.graph_id,
            title=g1.title,
            wish_raw=g1.wish_raw,
            license_policy=g1.license_policy,
            style_preset_id=g1.style_preset_id,
            asset_vault=g1.asset_vault,
            shots=(g1.shots[0], g1.shots[1], s3_mod),
            edges=g1.edges,
        )
        self.assertEqual(diff_shot_graphs(g1, g3), {"changed": ["S03"], "unchanged": ["S01", "S02"], "added": [], "removed": []})
        raw = json.dumps(g3.to_dict(), ensure_ascii=False, allow_nan=False)
        self.assertEqual(json.loads(raw)["schema_version"], "3.0")

    def test_otio_bridge(self) -> None:
        g = _make_graph()
        otio = bridge_to_otio_shot_graph(g)
        self.assertIsInstance(otio, ShotGraph)
        self.assertEqual(otio.edit_cut_count, 3)
        self.assertEqual(len(otio.setup_payoffs), 1)
        self.assertEqual(otio.tracks[0].children[0].koma_uchi, "on-1s")
        self.assertEqual(otio.tracks[0].children[2].koma_uchi, "tome")
        json.dumps(otio.to_dict(), ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
