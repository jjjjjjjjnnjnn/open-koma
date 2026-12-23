# SPDX-License-Identifier: Apache-2.0
"""Static surgical repair action tables, priorities, and small coercion helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

FORBIDDEN_REPAIR_ACTIONS: frozenset[str] = frozenset({
    "random_seed_reroll",
    "blind_seed_reroll",
    "reroll_random_seed",
})

# Lower number executes earlier in a multi-defect surgical repair pass.
ACTION_PRIORITY: dict[str, int] = {
    "concept_rediverge": 1,
    "regenerate_voice_first": 2,
    "qwen_edit_frame0_anchor": 3,
    "enable_frame0_guide_lighting_lock": 3,
    "add_guide_acting_audio_reinject": 4,
    "cel_anchor_and_stg_boost": 5,
    "video_t1_noise_branch": 6,
    "inject_listener_reaction_beat": 6,
    "tighten_luma_ceiling": 7,
    "fun_controlnet_masked_inpaint": 8,
    "apply_anime_cadence_resample": 8,
    "expand_add_guide_bridge_and_normalize": 9,
    "apply_audio_true_peak_limiter": 10,
    "compress_to_single_climax_beat": 1,
    "purge_unprompted_setting_anchor": 2,
    "enforce_spatial_cast_separation_and_turnaround": 3,
    "lock_world_ledger_prop_anchor": 3,
    "sanitize_soundscape_and_recast_actor_lines": 4,
    "insert_neutral_or_ots_axis_bridge": 5,
    "rerender_camera_rig": 3,
}

DEFAULT_ACTION_PARAMS: dict[str, dict[str, Any]] = {
    "fun_controlnet_masked_inpaint": {"node": "MiniMaxH3FunControlNetApply", "mask_feather_px": 8, "preserve_audio": True},
    "add_guide_acting_audio_reinject": {"node": "MiniMaxH3AddGuide", "audio_mode": "mode2_expressive_tts_addguide", "reinject_gain_db": 0.0},
    "cel_anchor_and_stg_boost": {"stg_scale_delta": 0.35, "cel_ink_anchor_weight": 1.15, "disable_3d_plastic_terms": True},
    "expand_add_guide_bridge_and_normalize": {"bridge_overlap_frames": 9, "normalize_luma_rms": True, "node": "H3ChainNormalize"},
    "qwen_edit_frame0_anchor": {"node": "QwenImageEditFrame0", "enforce_unmirrored_settei": True, "verify_asymmetric_traits": True},
    "video_t1_noise_branch": {"branch_mode": "video_t1_structured_tree", "num_branches": 3, "preserve_seed_anchor": True},
    "tighten_luma_ceiling": {"max_mean_luma_255": 205.0, "max_border_luma_255": 205.0, "apply_highlight_rolloff": True},
    "regenerate_voice_first": {"voice_first": True, "min_completion_ratio": 0.96, "padding_tail_ms": 180},
    "concept_rediverge": {"k_candidates": 5, "enforce_cliche_blacklist": True, "discard_current_treatment": True},
    "apply_anime_cadence_resample": {
        "target_eff_dps_band": [10.9, 13.4],
        "container_fps": 24.0,
        "preferred_cadence": "on2s_or_on3s_adaptive",
        "preserve_audio_sync": True,
    },
    "enable_frame0_guide_lighting_lock": {
        "node": "MiniMaxH3AddGuide",
        "anchor_frame_index": 0,
        "lock_face_roi_exposure": True,
        "max_lighting_pop_delta_255": 24.0,
    },
    "inject_listener_reaction_beat": {
        "mode": "single_subject_reaction_relay",
        "inject_eye_lead_frames": 3,
        "inject_blink_bridge": True,
        "forbid_static_listener": True,
    },
    "apply_audio_true_peak_limiter": {
        "target_peak_dbfs": -1.0,
        "max_allowed_peak_dbfs": -0.5,
        "ffmpeg_filter": "alimiter=limit=0.89125:level=false:attack=5:release=50",
        "preserve_sync": True,
    },
    "compress_to_single_climax_beat": {
        "max_climax_beats": 1,
        "merge_secondary_peaks_into_setup": True,
    },
    "purge_unprompted_setting_anchor": {
        "strip_unprompted_weather_setting_tokens": True,
        "rebind_to_wish_anchors": True,
    },
    "insert_neutral_or_ots_axis_bridge": {
        "allowed_bridge_scales": ["OTS", "EWS", "WS", "establishing"],
        "preserve_180_axis": True,
    },
    "enforce_spatial_cast_separation_and_turnaround": {
        "require_turnaround_sheet_views": ["front", "three_quarter", "side_profile", "back"],
        "enforce_disjoint_blocking_boxes": True,
    },
    "lock_world_ledger_prop_anchor": {
        "require_explicit_drop_prop_or_cut_location": True,
        "propagate_active_props_across_blocks": True,
    },
    "sanitize_soundscape_and_recast_actor_lines": {
        "strip_numeric_voice_targets_and_dbfs": True,
        "route_dialogue_through_acting_router": True,
    },
    "rerender_camera_rig": {
        "require_3d_camera_parallax_rig": True,
        "lock_focal_length_or_dolly_axis": True,
        "forbid_masked_inpaint_substitution": True,
        "rerender_full_shot": True,
    },
}

THREE_SECOND_KILL_LAYER_MAP: dict[str, dict[str, str]] = {
    "prop_deforms": {
        "layer": "keyframe",
        "action": "keyframe_add_prop_turnaround",
        "rationale": "Bind a neutral-grey 3-view prop turnaround sheet to keyframe and video stages.",
    },
    "object_permanence_fail": {
        "layer": "keyframe",
        "action": "keyframe_add_prop_turnaround",
        "rationale": "Lock prop silhouette across views via 3-view turnaround anchoring.",
    },
    "closeup_face_blur": {
        "layer": "camera",
        "action": "lens_50_85mm_slow_camera",
        "rationale": "Switch close-ups to 50-85mm framing with slow camera drift to stabilize facial detail.",
    },
    "mid_action_teleport": {
        "layer": "script",
        "action": "script_one_shot_one_intent",
        "rationale": "Split shot to enforce one continuous physical trajectory per ~5s beat.",
    },
    "hidden_letterbox_bars": {
        "layer": "compositor",
        "action": "compositor_center_crop_fullframe",
        "rationale": "Center-crop persistent top/bottom black bars in compositor to restore full-frame output.",
    },
}


def extract_gate_pass_map(report: Mapping[str, Any]) -> dict[str, bool]:
    src = report.get("gates") if isinstance(report.get("gates"), Mapping) else report
    out: dict[str, bool] = {}
    for k, v in src.items():
        if isinstance(v, bool):
            out[str(k)] = v
        elif isinstance(v, Mapping) and isinstance(v.get("passed"), bool):
            out[str(k)] = v["passed"]
    return out


def interpret_repair_outcome(outcome: Any) -> bool:
    if isinstance(outcome, bool):
        return outcome
    if isinstance(outcome, Mapping):
        for key in ("resolved", "passed", "accepted"):
            if isinstance(outcome.get(key), bool):
                return bool(outcome[key])
        return False
    return False


__all__ = [
    "ACTION_PRIORITY",
    "DEFAULT_ACTION_PARAMS",
    "FORBIDDEN_REPAIR_ACTIONS",
    "THREE_SECOND_KILL_LAYER_MAP",
    "extract_gate_pass_map",
    "interpret_repair_outcome",
]
