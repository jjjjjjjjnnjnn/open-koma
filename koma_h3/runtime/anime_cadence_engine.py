"""Thin backward-compatible facade delegating to `koma_h3.satsuei.cadence_stream` (Apache-2.0)."""

from koma_h3.satsuei.cadence_stream import (
    DEFAULT_GRAIN_CALIBRATED_DIFF_THRESH,
    EFF_DPS_TARGET_MAX,
    EFF_DPS_TARGET_MIN,
    REAL_ANIME_BENCHMARKS,
    apply_anime_cadence,
    apply_anime_cadence_streaming,
    compare_cadence_to_benchmarks,
    compute_cadence_telemetry,
    compute_streaming_motion_scores,
    estimate_streaming_ram_mib,
    plan_cadence_indices,
    subtract_ego_camera_flow,
)

__all__ = [
    "DEFAULT_GRAIN_CALIBRATED_DIFF_THRESH",
    "EFF_DPS_TARGET_MAX",
    "EFF_DPS_TARGET_MIN",
    "REAL_ANIME_BENCHMARKS",
    "apply_anime_cadence",
    "apply_anime_cadence_streaming",
    "compare_cadence_to_benchmarks",
    "compute_cadence_telemetry",
    "compute_streaming_motion_scores",
    "estimate_streaming_ram_mib",
    "plan_cadence_indices",
    "subtract_ego_camera_flow",
]
