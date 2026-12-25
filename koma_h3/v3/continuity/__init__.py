# SPDX-License-Identifier: Apache-2.0
"""v3 continuity module: live end-frame state reader and layered surgical repair."""

from __future__ import annotations

from koma_h3.v3.continuity.anime_roi_plugin import (
    ANIME_28_LANDMARK_GROUPS,
    HYSTS_HRNETV2_REPO,
    HystsAnimeLandmarkDetector,
    create_anime_landmark_roi_provider,
    describe_anime_roi_plugin,
    extract_rois_from_28_landmarks,
)
from koma_h3.v3.continuity.director_craft import (
    CAMERA_MOVES, EDIT_BRIDGES, EYELINE_DIRS, SHOT_SCALES, CinemaShotPlan,
    apply_wave4_dialogue_ma_and_room_mix, audit_action_dialogue_contradiction,
    audit_cinema_grammar, audit_cut_transition_smoothness, audit_ma_silence_pocket,
    audit_ref_image_craft,
)
from koma_h3.v3.continuity.floorplan_and_critic import (
    ALL_CRITIC_AXES,
    CRITIC_AXES,
    CRITIC_PATCH_WHITELIST,
    DIRECTOR_CRITIC_AXES,
    PROP_MASS_HPF_HZ,
    VALID_LIGHT_SIDES,
    MultimodalCriticProtocol,
    MultimodalCriticVerdict,
    SceneFloorplanLock,
    apply_critic_patches_to_graph,
    apply_unified_room_acoustics_plan,
    build_draft_review_packet,
    build_qwen_omni_critic_prompt,
    parse_multimodal_critic_response,
)
from koma_h3.v3.continuity.frame_state_reader import FrameStateReader, audit_handover_continuity
from koma_h3.v3.continuity.portrait_registry import (
    MAX_H3_REF_IMAGES,
    PORTRAIT_VIEWS,
    CharacterPortraitEntry,
    CharacterPortraitRegistry,
    GatedWorldStateStore,
    PortraitViewRef,
)
from koma_h3.v3.continuity.release_audit_v3 import (
    audit_audio_gravity_and_space,
    audit_audio_mood_and_layers,
    audit_multiregion_consistency,
    audit_resolution_authenticity,
    audit_shot_acting_and_motion,
    audit_spatial_continuity_and_axis,
    evaluate_whole_film_release,
)
from koma_h3.v3.continuity.surgical_repair_v3 import (
    REPAIR_LAYERS, LayeredSurgicalRepairer, repair_silent_tail_mouth_freeze,
)

__all__ = [
    "ALL_CRITIC_AXES", "ANIME_28_LANDMARK_GROUPS", "CAMERA_MOVES", "CRITIC_AXES", "CRITIC_PATCH_WHITELIST",
    "CharacterPortraitEntry", "CharacterPortraitRegistry", "CinemaShotPlan", "DIRECTOR_CRITIC_AXES",
    "EDIT_BRIDGES", "EYELINE_DIRS", "FrameStateReader",
    "GatedWorldStateStore", "HYSTS_HRNETV2_REPO", "HystsAnimeLandmarkDetector", "LayeredSurgicalRepairer",
    "MAX_H3_REF_IMAGES", "MultimodalCriticProtocol", "MultimodalCriticVerdict",
    "PORTRAIT_VIEWS", "PROP_MASS_HPF_HZ", "PortraitViewRef", "REPAIR_LAYERS", "SHOT_SCALES",
    "SceneFloorplanLock", "VALID_LIGHT_SIDES",
    "apply_critic_patches_to_graph", "apply_unified_room_acoustics_plan", "apply_wave4_dialogue_ma_and_room_mix",
    "audit_action_dialogue_contradiction", "audit_audio_gravity_and_space", "audit_audio_mood_and_layers",
    "audit_cinema_grammar", "audit_cut_transition_smoothness", "audit_handover_continuity",
    "audit_ma_silence_pocket", "audit_multiregion_consistency", "audit_ref_image_craft",
    "audit_resolution_authenticity", "audit_shot_acting_and_motion",
    "audit_spatial_continuity_and_axis", "build_draft_review_packet", "build_qwen_omni_critic_prompt",
    "create_anime_landmark_roi_provider", "describe_anime_roi_plugin", "evaluate_whole_film_release",
    "extract_rois_from_28_landmarks", "parse_multimodal_critic_response", "repair_silent_tail_mouth_freeze",
]
