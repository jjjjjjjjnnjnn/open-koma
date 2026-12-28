# SPDX-License-Identifier: Apache-2.0
"""Three deterministic Phase 9 v0.6.2 koma-bench fixtures plus clean controls (pure stdlib at import; lazy NumPy)."""
from __future__ import annotations

from typing import Any

V062_DEFECT_CLASSES: tuple[str, ...] = (
    "clip_harvester_artifact_tail_and_edl",
    "jianying_draft_spec_and_coverage",
    "audio_chorus_and_rise_detector",
)

__all__ = ["V062_DEFECT_CLASSES", "V062_RUNNERS"]


def _synth_moving_clip(np: Any, *, frames: int, h: int, w: int, base_rgb: tuple[int, int, int], tail_artifact: bool = False) -> Any:
    seq = np.zeros((frames, h, w, 3), dtype=np.uint8)
    seq[:] = np.asarray(base_rgb, dtype=np.uint8)
    for t in range(frames):
        # Smooth continuous shot with a crisp impact jump at midpoint (stays below cut_threshold=22).
        x0 = min(w - 18, 6 + t * 2 + (5 if t >= frames // 2 else 0))
        y0 = 10
        seq[t, y0:y0 + 28, x0:x0 + 16] = (235, 225, 210)
        seq[t, y0 + 6:y0 + 20, x0 + 4:x0 + 12] = (28, 32, 42)
    if tail_artifact:
        # Smeared low-sharpness whip-blur tail staying within same shot (mad < cut_threshold=22, exercises _trim_tail).
        base = seq[-4].astype(np.float32)
        for idx in range(3):
            arr = base.copy()
            for _ in range(10 + idx * 4):
                p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
                arr = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0
            seq[-3 + idx] = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return seq


def _case_clip_harvester_artifact_tail_and_edl() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.satsuei.clip_harvester_v3 import harvest_ai_clip_moments, plan_harvested_edl

    clip_a = _synth_moving_clip(np, frames=20, h=48, w=64, base_rgb=(45, 70, 110), tail_artifact=True)
    clip_b = _synth_moving_clip(np, frames=20, h=48, w=64, base_rgb=(110, 60, 50), tail_artifact=False)
    clip_c = _synth_moving_clip(np, frames=20, h=48, w=64, base_rgb=(50, 105, 75), tail_artifact=False)

    h_bad = harvest_ai_clip_moments({"clipA": clip_a}, fps=24.0, min_moment_s=0.25, max_moment_s=1.0, trim_artifact_tail=True)
    slots_bad = [
        {"slot_id": "s1", "target_s": 0.0, "duration_s": 0.5},
        {"slot_id": "s2", "target_s": 0.5, "duration_s": 0.5},
        {"slot_id": "s3", "target_s": 1.0, "duration_s": 0.5},
    ]
    edl_bad = plan_harvested_edl(h_bad["moments"], slots_bad, max_recycle_ratio=0.35)

    h_clean = harvest_ai_clip_moments({"clipA": clip_a, "clipB": clip_b, "clipC": clip_c}, fps=24.0, min_moment_s=0.25, max_moment_s=1.0, trim_artifact_tail=True)
    edl_clean = plan_harvested_edl(h_clean["moments"], slots_bad, max_recycle_ratio=0.35)

    trimmed_ok = h_bad["trimmed_tail_count"] >= 1 and all(m["end_frame"] <= 17 for m in h_bad["moments"])
    return (
        {
            "defect_class": "clip_harvester_artifact_tail_and_edl",
            "detected": trimmed_ok and (not edl_bad["passed"]) and ("excess_shot_recycling" in edl_bad["defects"]),
            "defects": list(edl_bad["defects"]),
            "trimmed_tail_count": h_bad["trimmed_tail_count"],
        },
        {
            "defect_class": "clip_harvester_artifact_tail_and_edl",
            "passed": bool(h_clean["passed"]) and bool(edl_clean["passed"]) and edl_clean["recycle_ratio"] == 0.0,
            "defects": list(h_clean["defects"]) + list(edl_clean["defects"]),
        },
    )


def _case_jianying_draft_spec_and_coverage() -> tuple[dict[str, Any], dict[str, Any]]:
    from koma_h3.v3.nle_jianying import build_jianying_draft_spec
    from koma_h3.v3.satsuei.beat_fx_compositor_v3 import BeatFxShotSpec, validate_edl_frame_coverage

    bad_shots = [
        BeatFxShotSpec("s0", "act1", 0.0, 0.5, "c0"),
        BeatFxShotSpec("s1", "act2", 0.7, 0.5, "c1"),
        BeatFxShotSpec("s2", "act2", 1.0, 0.5, "c2"),
    ]
    clean_shots = [
        BeatFxShotSpec("s0", "act1", 0.0, 0.5, "c0"),
        BeatFxShotSpec("s1", "act2", 0.5, 0.5, "c1"),
        BeatFxShotSpec("s2", "act2", 1.0, 0.5, "c2"),
    ]
    cov_bad = validate_edl_frame_coverage(bad_shots, total_frames=90, fps=60.0)
    cov_clean = validate_edl_frame_coverage(clean_shots, total_frames=90, fps=60.0)

    spec = build_jianying_draft_spec(
        {
            "fps": 60,
            "bgm_path": "audio/bgm_track.wav",
            "shots": [
                {"shot_id": "s0", "frame_count": 30, "media_path": "clips/c0.mp4", "speed": 1.25, "zoom_start": 1.0, "zoom_end": 1.08, "transition": "闪白", "source_duration_us": 625000},
                {"shot_id": "s1", "frame_count": 30, "media_path": "clips/c1.mp4"},
            ],
        },
        script_name="bench_jy_v062",
    )
    vs0 = spec["tracks"]["video_track"][0]
    spec_ok = (
        vs0.get("speed") == 1.25
        and vs0.get("zoom_start") == 1.0
        and vs0.get("zoom_end") == 1.08
        and vs0.get("transition") == "闪白"
        and vs0.get("source_duration_us") == 625000
        and spec.get("bgm_path") == "audio/bgm_track.wav"
    )
    return (
        {
            "defect_class": "jianying_draft_spec_and_coverage",
            "detected": (not cov_bad["passed"]) and ("edl_frame_gap" in cov_bad["defects"]) and ("edl_frame_overlap" in cov_bad["defects"]),
            "defects": list(cov_bad["defects"]),
        },
        {
            "defect_class": "jianying_draft_spec_and_coverage",
            "passed": bool(cov_clean["passed"]) and spec_ok,
            "defects": list(cov_clean["defects"]),
        },
    )


def _case_audio_chorus_and_rise_detector() -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from koma_h3.v3.audio.beat_energy_v3 import build_half_beat_grid, detect_buildup_to_drop_rises, find_top_chorus_windows

    sr = 8000
    t = np.arange(sr * 10, dtype=np.float64) / float(sr)
    quiet = np.full(sr * 10, 0.002, dtype=np.float64) * np.sin(2.0 * np.pi * 220.0 * t)
    bad_rise = detect_buildup_to_drop_rises(quiet, sr)
    bad_beat_rejected = False
    try:
        build_half_beat_grid([0.5, 0.4, 1.0])
    except ValueError:
        bad_beat_rejected = True

    # Quiet buildup [0..4s], loud chorus drop [4..8s], calm outro [8..10s].
    env = np.where((t >= 4.0) & (t < 8.0), 0.7, 0.08)
    song = env * np.sin(2.0 * np.pi * 440.0 * t)
    chorus = find_top_chorus_windows(song, sr, window_s=2.0, top_k=2, hop_s=0.25)
    rises = detect_buildup_to_drop_rises(song, sr, rise_ratio_min=1.5, min_spacing_s=1.0)
    grid = build_half_beat_grid([0.0, 0.5, 1.0, 1.5])
    top_w = chorus["windows"][0]
    chorus_ok = 3.5 <= top_w["start_s"] <= 6.5 and top_w["rms"] > 0.4
    rise_ok = rises["event_count"] >= 1 and any(3.5 <= e["time_s"] <= 4.5 for e in rises["events"])
    grid_ok = len(grid) == 7 and grid == sorted(grid)
    return (
        {
            "defect_class": "audio_chorus_and_rise_detector",
            "detected": bad_rise["event_count"] == 0 and bad_beat_rejected,
            "defects": ["flat_audio_no_rise"] if bad_rise["event_count"] == 0 else [],
        },
        {
            "defect_class": "audio_chorus_and_rise_detector",
            "passed": chorus_ok and rise_ok and grid_ok,
            "defects": [] if (chorus_ok and rise_ok and grid_ok) else ["audio_analysis_mismatch"],
        },
    )


V062_RUNNERS = (
    _case_clip_harvester_artifact_tail_and_edl,
    _case_jianying_draft_spec_and_coverage,
    _case_audio_chorus_and_rise_detector,
)
