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
    build_per_shot_vlm_audit_prompt,
    build_qwen_omni_critic_prompt,
    extract_first_json_object,
    parse_multimodal_critic_response,
)
from koma_h3.v3.continuity.identity_guard import (
    audit_background_night_consistency,
    audit_outfit_sleeve_bleed,
    audit_per_shot_vlm_veto,
)
from koma_h3.v3.continuity.ref_binding_guard import (
    VALID_REF_ROLES,
    RefImageSlot,
    audit_shot_ref_binding,
    compile_strict_subject_definitions,
    format_multi_speaker_dialogue_lines,
    sanitize_camera_move_clause,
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
    audit_video_design_bundle,
    evaluate_whole_film_release,
)
from koma_h3.v3.continuity.spatial_stage_contract import (
    REQUIRED_DIALOGUE_ANCHORS,
    VALID_CROSSING_MOTIVATIONS,
    ActorPlacement2D,
    CameraStation2D,
    LightPlacement2D,
    StageAnchorView,
    StageFloorplan2D,
    audit_spatial_stage_and_180_axis,
    render_floorplan_180_svg,
)
from koma_h3.v3.continuity.structured_critic_v3 import (
    CRITIC_AXES_ENUM,
    CRITIC_MODEL_TIERS,
    CRITIC_SEVERITY_ENUM,
    ExclusiveGpuLeaseSpec,
    build_critic_gbnf_grammar,
    build_critic_json_schema,
    evaluate_gpu_lease,
    parse_and_validate_critic_response,
    resolve_critic_runtime_compat,
    select_critic_profile,
)
from koma_h3.v3.continuity.surgical_repair_v3 import (
    REPAIR_LAYERS, LayeredSurgicalRepairer, repair_silent_tail_mouth_freeze,
)

__all__ = [
    "ALL_CRITIC_AXES", "ANIME_28_LANDMARK_GROUPS", "ActorPlacement2D", "CAMERA_MOVES", "CRITIC_AXES", "CRITIC_AXES_ENUM",
    "CRITIC_MODEL_TIERS", "CRITIC_PATCH_WHITELIST", "CRITIC_SEVERITY_ENUM", "CameraStation2D",
    "CharacterPortraitEntry", "CharacterPortraitRegistry", "CinemaShotPlan", "DIRECTOR_CRITIC_AXES",
    "EDIT_BRIDGES", "EYELINE_DIRS", "ExclusiveGpuLeaseSpec", "FrameStateReader",
    "GatedWorldStateStore", "HYSTS_HRNETV2_REPO", "HystsAnimeLandmarkDetector", "LayeredSurgicalRepairer", "LightPlacement2D",
    "MAX_H3_REF_IMAGES", "MultimodalCriticProtocol", "MultimodalCriticVerdict",
    "PORTRAIT_VIEWS", "PROP_MASS_HPF_HZ", "PortraitViewRef", "REPAIR_LAYERS", "REQUIRED_DIALOGUE_ANCHORS", "RefImageSlot", "SHOT_SCALES",
    "SceneFloorplanLock", "StageAnchorView", "StageFloorplan2D", "VALID_CROSSING_MOTIVATIONS", "VALID_LIGHT_SIDES", "VALID_REF_ROLES",
    "apply_critic_patches_to_graph", "apply_unified_room_acoustics_plan", "apply_wave4_dialogue_ma_and_room_mix",
    "audit_action_dialogue_contradiction", "audit_audio_gravity_and_space", "audit_audio_mood_and_layers",
    "audit_background_night_consistency", "audit_cinema_grammar", "audit_cut_transition_smoothness",
    "audit_handover_continuity", "audit_ma_silence_pocket", "audit_multiregion_consistency",
    "audit_outfit_sleeve_bleed", "audit_per_shot_vlm_veto", "audit_ref_image_craft",
    "audit_resolution_authenticity", "audit_shot_acting_and_motion", "audit_shot_ref_binding",
    "audit_spatial_continuity_and_axis", "audit_spatial_stage_and_180_axis", "audit_video_design_bundle", "build_critic_gbnf_grammar",
    "build_critic_json_schema", "build_draft_review_packet", "build_per_shot_vlm_audit_prompt",
    "build_qwen_omni_critic_prompt", "compile_strict_subject_definitions",
    "create_anime_landmark_roi_provider", "describe_anime_roi_plugin", "evaluate_gpu_lease", "evaluate_whole_film_release",
    "extract_first_json_object", "extract_rois_from_28_landmarks", "format_multi_speaker_dialogue_lines",
    "parse_and_validate_critic_response", "parse_multimodal_critic_response", "render_floorplan_180_svg", "repair_silent_tail_mouth_freeze",
    "resolve_critic_runtime_compat", "sanitize_camera_move_clause", "select_critic_profile",
]
