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
from koma_h3.v3.continuity.frame_state_reader import FrameStateReader, audit_handover_continuity
from koma_h3.v3.continuity.portrait_registry import (
    MAX_H3_REF_IMAGES,
    PORTRAIT_VIEWS,
    CharacterPortraitEntry,
    CharacterPortraitRegistry,
    GatedWorldStateStore,
    PortraitViewRef,
)
from koma_h3.v3.continuity.surgical_repair_v3 import (
    REPAIR_LAYERS,
    LayeredSurgicalRepairer,
    repair_silent_tail_mouth_freeze,
)

__all__ = [
    "ANIME_28_LANDMARK_GROUPS",
    "CharacterPortraitEntry",
    "CharacterPortraitRegistry",
    "FrameStateReader",
    "GatedWorldStateStore",
    "HYSTS_HRNETV2_REPO",
    "HystsAnimeLandmarkDetector",
    "LayeredSurgicalRepairer",
    "MAX_H3_REF_IMAGES",
    "PORTRAIT_VIEWS",
    "PortraitViewRef",
    "REPAIR_LAYERS",
    "audit_handover_continuity",
    "create_anime_landmark_roi_provider",
    "describe_anime_roi_plugin",
    "extract_rois_from_28_landmarks",
    "repair_silent_tail_mouth_freeze",
]
