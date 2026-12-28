#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline 16s 150 BPM demo builder & verifier for open-koma v0.6.1 (pure stdlib at import; lazy NumPy in self-test)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _build_demo_artifacts(*, h3_opt_in: bool = False, region: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.audio.comedy_mix_spec import (
        FoleyMassCueSpec,
        JlCutBridgeSpec,
        MaDropPocketSpec,
        build_comedy_audio_mix_plan,
    )
    from koma_h3.v3.engines.chained_window_planner import (
        adapt_h3_ref_markers_for_comfyui,
        plan_chained_h3_windows,
    )
    from koma_h3.v3.design.tome_and_beat_cut import plan_beat_synced_mv_cuts
    from koma_h3.v3.ir.capabilities import assert_backend_allowed
    from koma_h3.v3.qa.production_preflight import build_production_bundle

    eff_region = region.strip().upper()
    backend_id = "minimax_h3_a2" if h3_opt_in else "wan22_ti2v_5b"
    license_policy = "regional_community_opt_in" if h3_opt_in else "apache_only"
    if h3_opt_in:
        if not eff_region:
            raise PermissionError("--h3-opt-in requires explicit non-empty --region (e.g., --region CN)")
        assert_backend_allowed(backend_id, license_policy, eff_region)
    origin = "local_rtx5060_q4k" if h3_opt_in else "local_rtx5060_wan22_apache"

    mv_plan = plan_beat_synced_mv_cuts(
        bpm=150.0,
        total_duration_s=16.0,
        fps=24,
        beats_per_cut_pattern=(2.0, 1.0, 2.0, 3.0),
        visual_modes=("dark_corridor", "pop_graphic", "manga_collage", "shattered_mirror"),
        impact_beats=(4.0, 12.0, 20.0, 28.0),
        flash_frames_per_impact=2,
        min_cut_frames=8,
        origin=origin,
        backend_id=backend_id,
    )
    shot_plans = [
        plan_chained_h3_windows(
            s["slot_id"],
            s["duration_s"],
            backend_id=backend_id,
            license_policy=license_policy,
            region=eff_region,
            fps=24,
            vram_gb=8.0,
            prefer_fast_cutaway_56f=True,
        )
        for s in mv_plan["slots"]
    ]

    ledger: dict[str, Any] = {
        "schema_version": "1.0",
        "project": "neon-arcade-rhythm-study",
        "floorplan": {
            "dark_corridor": {"practical_light_side": "screen-left", "anchor": "neon_exit_sign"},
            "pop_graphic": {"practical_light_side": "screen-left", "anchor": "key_panel_left"},
        },
        "screen_axis": {"dash_direction": "RIGHT -> LEFT"},
        "prop_ledger": {
            "arcade_token": {"allowed_scenes": ["dark_corridor", "pop_graphic"], "forbidden_scenes": ["empty_void"]},
            "vinyl_badge": {"allowed_scenes": ["manga_collage", "shattered_mirror"], "forbidden_scenes": ["dark_corridor"]},
        },
        "banned_base_refs": ["contaminated_full_wrap_halo.png", "refs/old/checker_floor_bad.png"],
        "planned_durations_s": [s["duration_s"] for s in mv_plan["slots"]],
    }

    cuts = mv_plan["cut_times_s"]
    c_ma1 = cuts[3]
    c_ma2 = cuts[11]
    mix_plan = build_comedy_audio_mix_plan(
        mv_plan["timeline"],
        has_bgm_bed=True,
        bgm_bpm=150.0,
        bgm_target_dbfs=-26.0,
        bgm_hpf_hz=128.0,
        vocal_carve_hz=1350.0,
        vocal_carve_db=-3.5,
        ma_drops=[
            MaDropPocketSpec("ma_1_corridor_drop", round(c_ma1 - 0.30, 4), round(c_ma1 + 0.30, 4), duck_db=-24.0, ramp_ms=35.0, reason="beat_drop_pause"),
            MaDropPocketSpec("ma_2_mirror_freeze", round(c_ma2 - 0.30, 4), round(c_ma2 + 0.30, 4), duck_db=-22.0, ramp_ms=40.0, reason="mirror_stop_pause"),
        ],
        jl_bridges=[
            JlCutBridgeSpec(7, bridge_kind="j_cut", offset_s=0.20, label="beat_prelap_hook"),
        ],
        foley_cues=[
            FoleyMassCueSpec("neon_spark_chime", 1.80, 2.25, mass_class="light_prop"),
            FoleyMassCueSpec("arcade_door_slam", 6.20, 6.75, mass_class="heavy_impact"),
        ],
        dialogue_spans_s=[(0.80, 1.55), (10.10, 10.90)],
        tail_fade_s=1.2,
        target_lufs=-18.5,
        target_lra_min_lu=9.0,
        max_true_peak_dbtp=-1.5,
        mute_native_h3_audio=True,
    )

    session_stages = [
        {"stage_id": "bgm_optional_music_bed", "model_family": "acestep", "role": "optional_music_bed", "required_vram_gb": 4.0, "render_origin": origin, "upscale_pipeline": "real_cugan_2x"},
        {"stage_id": "video_dit", "model_family": "minimax_h3" if h3_opt_in else "wan22", "required_vram_gb": 5.5, "render_origin": origin, "upscale_pipeline": "real_cugan_2x"},
        {"stage_id": "upscale_cugan", "model_family": "real_cugan", "required_vram_gb": 2.5, "render_origin": origin, "upscale_pipeline": "real_cugan_2x"},
    ]
    bundle = build_production_bundle(
        "neon_arcade_rhythm_study",
        shot_plans,
        continuity_ledger=ledger,
        audio_mix_plan=mix_plan,
        session_stages=session_stages,
        origin=origin,
        vram_budget_gb=8.0,
        reserve_vram_gb=2.0,
        deliverable_kind="final_video",
        apache_only=(not h3_opt_in),
        region=eff_region,
    )
    bundle["backend_id"] = backend_id
    bundle["license_policy"] = license_policy
    bundle["region"] = eff_region
    if h3_opt_in:
        bundle["comfyui_prompt_preview"] = adapt_h3_ref_markers_for_comfyui(
            "<Image 1> sprints right-to-left past <Image 2> neon gate.",
            ref_count=2,
        )
    return mv_plan, bundle


def _run_audio_and_tome_self_test(bundle: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    from koma_h3.v3.audio.comedy_mix_spec import synthesize_bgm_ducking_envelope
    from koma_h3.v3.continuity.release_audit_v3 import audit_audio_gravity_and_space
    from koma_h3.v3.design.tome_and_beat_cut import ImpactHitstopSpec, TomeHoldSpec, audit_tome_and_hitstop_craft
    from koma_h3.v3.qa.continuity_edit_gate import audit_cut_audio_continuity
    from koma_h3.v3.satsuei.cel_satsuei_v3 import build_halo_free_sharpen_filter

    # 120f => 119 transitions: 3 planned 8f tome holds (24/120 = 0.20) + 2 WCAG-safe impact hitstops.
    diffs = np.full(119, 5.0, dtype=np.float64)
    diffs[6:13] = 0.1
    diffs[56:63] = 0.1
    diffs[96:103] = 0.1
    for c in (36, 80):
        diffs[c - 1] = 24.0
        diffs[c:c + 2] = 2.0
        diffs[c + 2:c + 5] = 0.1
        diffs[c + 5:c + 9] = 8.0
    tomes = [TomeHoldSpec("tome_1", 6, 8), TomeHoldSpec("tome_2", 56, 8), TomeHoldSpec("tome_3", 96, 8)]
    hits = [
        ImpactHitstopSpec("imp_1", 36, flash_frames=2, hitstop_frames=4, recoil_frames=4),
        ImpactHitstopSpec("imp_2", 80, flash_frames=2, hitstop_frames=4, recoil_frames=4),
    ]
    tome_rep = audit_tome_and_hitstop_craft(diffs, fps=24, planned_tome_holds=tomes, planned_hitstops=hits)
    sharpen = build_halo_free_sharpen_filter(cel_cas_only=True)

    mix_plan = bundle["audio_mix_plan"]
    sr = 48000
    env_pack = synthesize_bgm_ducking_envelope(mix_plan, sr=sr)
    env = env_pack["envelope"]
    t = np.arange(env.shape[0], dtype=np.float64) / float(sr)
    bgm_amp = (10.0 ** (-26.0 / 20.0)) * math.sqrt(2.0)
    mix = np.stack([
        bgm_amp * np.sin(2.0 * math.pi * 220.0 * t),
        bgm_amp * np.sin(2.0 * math.pi * 330.0 * t),
    ], axis=1) * env[:, None]

    for st, en in mix_plan["dialogue_spans_s"]:
        d0, d1 = int(round(st * sr)), int(round(en * sr))
        dt = t[d0:d1] - st
        dry = 0.05 * np.sin(2.0 * math.pi * 440.0 * dt)
        wet = 0.025 * np.sin(2.0 * math.pi * 440.0 * dt + 1.1)
        mix[d0:d1, 0] += dry + wet
        mix[d0:d1, 1] += dry - wet

    f0, f1 = int(round(1.80 * sr)), int(round(2.25 * sr))
    chime = 0.06 * np.sin(2.0 * math.pi * 1200.0 * (t[f0:f1] - 1.80))
    mix[f0:f1, 0] += chime
    mix[f0:f1, 1] += chime

    cut_rep = audit_cut_audio_continuity(
        mix, sr, mix_plan["cut_times_s"],
        allow_intentional_ma_cuts=env_pack["allow_intentional_ma_cuts"],
    )
    grav_rep = audit_audio_gravity_and_space(
        mix, sr,
        prop_mass_spans=[{"label": "neon_spark_chime", "start_s": 1.80, "end_s": 2.25, "mass_class": "light_prop"}],
        dialogue_spans_s=[tuple(x) for x in mix_plan["dialogue_spans_s"]],
        require_room_reverb=True,
        min_dialogue_stereo_reverb_db=-18.0,
    )
    return _dump({
        "tome_and_hitstop": tome_rep,
        "sharpen_filter": sharpen,
        "cut_audio_continuity": cut_rep,
        "audio_gravity_and_space": grav_rep,
        "envelope_min_gain": env_pack["min_gain"],
        "envelope_final_gain": env_pack["final_gain"],
    })


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build and offline-verify the 16s 150 BPM Neon Arcade Rhythm Study demo bundle.")
    ap.add_argument("--out", type=Path, default=None, help="Directory to write production_bundle.json.")
    ap.add_argument("--verify-only", action="store_true", help="Run all offline checks without writing files.")
    ap.add_argument("--h3-opt-in", action="store_true", help="Emit optional regional_community_opt_in minimax_h3_a2 preview plan with <Picture N> markers (requires explicit --region).")
    ap.add_argument("--region", type=str, default="", help="Explicit ISO region code for --h3-opt-in licensing gate (e.g., CN).")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON summary.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        mv_plan, bundle = _build_demo_artifacts(h3_opt_in=bool(args.h3_opt_in), region=str(args.region or ""))
    except (PermissionError, ValueError) as exc:
        err = {"schema_version": "1.0", "project": "neon-arcade-rhythm-study", "passed": False, "h3_opt_in": bool(args.h3_opt_in), "region": str(args.region or "").strip().upper(), "error": str(exc)}
        print(json.dumps(err, ensure_ascii=False, allow_nan=False) if args.json else f"[beat-pop-mv-demo] FAIL: {exc}")
        return 1

    if args.out is not None and not args.verify_only:
        args.out.mkdir(parents=True, exist_ok=True)
        out_name = "production_bundle.h3_opt_in.json" if args.h3_opt_in else "production_bundle.json"
        out_file = args.out / out_name
        out_file.write_text(json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    self_test = _run_audio_and_tome_self_test(bundle) if args.verify_only else None
    passed = bool(mv_plan["passed"]) and bool(bundle["preflight"]["passed"])
    if self_test is not None:
        passed = passed and all(bool(self_test[k]["passed"]) for k in ("tome_and_hitstop", "cut_audio_continuity", "audio_gravity_and_space")) and self_test["sharpen_filter"]["vf"] == "cas=0.28:planes=1"

    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "project": "neon-arcade-rhythm-study",
        "passed": passed,
        "h3_opt_in": bool(args.h3_opt_in),
        "backend_id": bundle["backend_id"],
        "license_policy": bundle["license_policy"],
        "region": bundle["region"],
        "bpm": mv_plan["bpm"],
        "total_duration_s": mv_plan["total_duration_s"],
        "slot_count": mv_plan["slot_count"],
        "duration_cv": mv_plan["duration_cv"],
        "wcag_passed": mv_plan["passed"],
        "bundle_preflight_passed": bundle["preflight"]["passed"],
        "ma_drop_ratio": bundle["audio_mix_plan"]["validation"]["ma_drop_ratio"],
        "session_barrier_count": bundle["session_plan"]["barrier_count"],
        "self_test": self_test,
    }
    if "comfyui_prompt_preview" in bundle:
        summary["comfyui_prompt_preview"] = bundle["comfyui_prompt_preview"]
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        preview_note = f" preview={bundle['comfyui_prompt_preview']['prompt']!r}" if "comfyui_prompt_preview" in bundle else ""
        print(f"[beat-pop-mv-demo] passed={passed} backend={bundle['backend_id']} policy={bundle['license_policy']} region={bundle['region'] or '-'} slots={mv_plan['slot_count']} cv={mv_plan['duration_cv']} ma_ratio={summary['ma_drop_ratio']}{preview_note}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
