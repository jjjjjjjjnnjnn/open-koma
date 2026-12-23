# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade delegating to `koma_h3.timing.*`."""

from __future__ import annotations

from koma_h3.timing.audio_beat_tracker import (
    _wav_to_mono_float,
    align_cuts_to_downbeats,
    audit_music_continuity_silences,
    detect_music_energy_events,
    estimate_wav_bpm_pure_numpy,
    track_spectral_flux_beats,
)
from koma_h3.timing.seam_normalize import (
    compute_luminance_match_params,
    compute_rms_match_gain_db,
    match_block_audio_rms,
    normalize_seam_audio_rms,
    normalize_seam_frames_luma,
)
from koma_h3.timing.temporal_grid import (
    RationalCutFramePlan,
    align_guide_clip_length,
    align_h3_frames,
    align_ltx_frames,
    align_wan_frames,
    build_chain_segment_plan,
    build_choreography_timeline,
    compute_tail_audio_window,
    plan_bpm_cuts,
    plan_cuts,
    resolve_add_guide_frame_index,
    snap_frames_to_grid,
)
from koma_h3.timing.timeline_ledger import (
    OP_TYPOGRAPHY_MODES,
    compile_op_blueprint_timeline,
    compute_timeline_duration_ledger,
    verify_cut_frame_identities,
)

__all__ = [
    "OP_TYPOGRAPHY_MODES",
    "RationalCutFramePlan",
    "_wav_to_mono_float",
    "align_cuts_to_downbeats",
    "align_guide_clip_length",
    "align_h3_frames",
    "align_ltx_frames",
    "align_wan_frames",
    "audit_music_continuity_silences",
    "build_chain_segment_plan",
    "build_choreography_timeline",
    "compile_op_blueprint_timeline",
    "compute_luminance_match_params",
    "compute_rms_match_gain_db",
    "compute_tail_audio_window",
    "compute_timeline_duration_ledger",
    "detect_music_energy_events",
    "estimate_wav_bpm_pure_numpy",
    "match_block_audio_rms",
    "normalize_seam_audio_rms",
    "normalize_seam_frames_luma",
    "plan_bpm_cuts",
    "plan_cuts",
    "resolve_add_guide_frame_index",
    "snap_frames_to_grid",
    "track_spectral_flux_beats",
    "verify_cut_frame_identities",
]
