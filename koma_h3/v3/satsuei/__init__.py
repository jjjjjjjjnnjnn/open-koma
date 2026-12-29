# SPDX-License-Identifier: Apache-2.0
"""Tier-3 hybrid anime VFX overlays and reference collage builders for open-koma v3."""

from __future__ import annotations

from koma_h3.v3.satsuei.anime_vfx_overlay import (
    apply_anime_speed_lines,
    apply_impact_frame_and_hitstop,
    build_storyboard_collage_ref,
    render_diegetic_signage_overlay,
)
from koma_h3.v3.satsuei.beat_fx_compositor_v3 import (
    VALID_COLOR_GRADES,
    BeatFxShotSpec,
    audit_beat_fx_edl,
    build_ffmpeg_bgr24_pipe_command,
    render_beat_fx_shot,
    render_edl_to_mp4_pipe,
    validate_edl_frame_coverage,
)
from koma_h3.v3.satsuei.boutique_clean_cel_v3 import (
    BoutiqueCleanCelSpec,
    apply_boutique_selective_chroma_cel,
    apply_sakuga_hitstop_and_clash_accent,
    audit_boutique_clean_cel_quality,
)
from koma_h3.v3.satsuei.clip_harvester_v3 import (
    VALID_ENERGY_TIERS,
    KeyMomentSpec,
    harvest_ai_clip_moments,
    plan_harvested_edl,
)
from koma_h3.v3.satsuei.cel_purify_v3 import (
    VALID_DIS_PRESETS,
    VALID_FLAT_MODES,
    CelPurifyConfig,
    audit_cel_block_cleanliness,
    purify_cel_frame,
    purify_cel_sequence,
)
from koma_h3.v3.satsuei.cel_satsuei_v3 import (
    CelSatsueiConfig,
    apply_cel_speckle_scrub,
    apply_directional_irotresu_and_para,
    apply_ending_breath_fade,
    apply_low_strength_color_match,
    apply_saturation_ceiling,
    audit_ycbcr_color_burn,
    build_halo_free_sharpen_filter,
    compose_bg_rife_char_hold,
)
from koma_h3.v3.satsuei.clip_trimmer_v3 import (
    DEFAULT_AUDIO_SAMPLE_RATE,
    DEFAULT_CONCAT_PROTOCOL_WHITELIST,
    build_ffmpeg_concat_command,
    build_ffmpeg_concat_manifest,
    build_ffmpeg_trim_command,
    compute_movie_timescale,
    execute_ffmpeg_trim_or_concat,
    trim_and_concat_plan,
    trim_frames_numpy,
)
from koma_h3.v3.satsuei.diegetic_insert_compositor_v3 import (
    DiegeticQuadSpec,
    audit_diegetic_insert_authenticity,
    composite_diegetic_insert_sequence,
)
from koma_h3.v3.satsuei.graphic_insert_v3 import (
    render_clock_countdown_frames,
    render_monitor_alert_frames,
    render_phone_notification_frames,
)
from koma_h3.v3.satsuei.homography_satsuei import (
    apply_linear_satsuei_grade,
    composite_warped_signage,
    order_quad_corners,
    solve_homography_4pt,
    warp_rgba_homography,
)
from koma_h3.v3.satsuei.layered_bg_lock_v3 import (
    audit_sol_bg_lock_and_cadence,
    lock_painted_background_sequence,
    prepare_painted_bg_plate,
    remap_to_sol_cadence,
)

__all__ = [
    "BeatFxShotSpec",
    "BoutiqueCleanCelSpec",
    "CelPurifyConfig",
    "CelSatsueiConfig",
    "DEFAULT_AUDIO_SAMPLE_RATE",
    "DEFAULT_CONCAT_PROTOCOL_WHITELIST",
    "DiegeticQuadSpec",
    "KeyMomentSpec",
    "VALID_COLOR_GRADES",
    "VALID_DIS_PRESETS",
    "VALID_ENERGY_TIERS",
    "VALID_FLAT_MODES",
    "apply_anime_speed_lines",
    "apply_boutique_selective_chroma_cel",
    "apply_cel_speckle_scrub",
    "apply_directional_irotresu_and_para",
    "apply_ending_breath_fade",
    "apply_impact_frame_and_hitstop",
    "apply_linear_satsuei_grade",
    "apply_low_strength_color_match",
    "apply_sakuga_hitstop_and_clash_accent",
    "apply_saturation_ceiling",
    "audit_beat_fx_edl",
    "audit_boutique_clean_cel_quality",
    "audit_cel_block_cleanliness",
    "audit_diegetic_insert_authenticity",
    "audit_sol_bg_lock_and_cadence",
    "audit_ycbcr_color_burn",
    "build_ffmpeg_bgr24_pipe_command",
    "build_ffmpeg_concat_command",
    "build_ffmpeg_concat_manifest",
    "build_ffmpeg_trim_command",
    "build_halo_free_sharpen_filter",
    "build_storyboard_collage_ref",
    "compose_bg_rife_char_hold",
    "composite_diegetic_insert_sequence",
    "composite_warped_signage",
    "compute_movie_timescale",
    "execute_ffmpeg_trim_or_concat",
    "harvest_ai_clip_moments",
    "lock_painted_background_sequence",
    "order_quad_corners",
    "plan_harvested_edl",
    "prepare_painted_bg_plate",
    "purify_cel_frame",
    "purify_cel_sequence",
    "remap_to_sol_cadence",
    "render_beat_fx_shot",
    "render_clock_countdown_frames",
    "render_diegetic_signage_overlay",
    "render_edl_to_mp4_pipe",
    "render_monitor_alert_frames",
    "render_phone_notification_frames",
    "solve_homography_4pt",
    "trim_and_concat_plan",
    "trim_frames_numpy",
    "validate_edl_frame_coverage",
    "warp_rgba_homography",
]
