# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade re-exporting `koma_h3.contracts_types.*`.

Zero torch/numpy imports. Retains literal `OPTICS_DEFECT_CODES` declaration so
static AST contract checks can inspect it directly.
"""

from __future__ import annotations

OPTICS_DEFECT_CODES: frozenset[str] = frozenset({
    "DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE",
    "DEFECT_ZOOM_PERSPECTIVE_WARP",
})

from koma_h3.contracts_types import (  # noqa: E402
    AVDiffusionExecutorProtocol,
    AnchorRecordProtocol,
    BackendCompilerProtocol,
    BeatGridSpec,
    CameraOpticsSpec,
    CharacterVoiceBible,
    ClipCriticProtocol,
    CreativeModelProfile,
    CutFramePlan,
    DefectTrace,
    DepthPlaneParallaxSpec,
    EXECUTED_STAGE_STATUSES,
    FORBIDDEN_BIOMETRIC_ANCHOR_TAGS,
    KeyframeExecutorProtocol,
    MasterClock,
    OPTICS_DEFECT_CODES as _TYPES_OPTICS_DEFECT_CODES,
    PARALLAX_EXPECTED_MOVEMENTS,
    RepairRouterProtocol,
    SceneAudioBlueprint,
    SeedPrunerProtocol,
    StageExecutionReport,
    StoryWriterProtocol,
    StyleContract,
    TemporalGrid,
    VALID_CAMERA_MOVEMENTS,
    VALID_CLOCK_SOURCES,
    VALID_DEFECT_CODES,
    VALID_DEPTH_MECHANISMS,
    VALID_SEVERITY_RANKS,
    VALID_STAGE_STATUSES,
    VALID_TEMPORAL_RULES,
    VideoFinishExecutorProtocol,
    VoiceSynthesisExecutorProtocol,
    WorldMemoryProtocol,
    WorldSnapshotProtocol,
    summarize_stage_render_status,
)

if OPTICS_DEFECT_CODES != _TYPES_OPTICS_DEFECT_CODES:
    raise RuntimeError("OPTICS_DEFECT_CODES drifted between contracts facade and contracts_types")

__all__ = [
    "AVDiffusionExecutorProtocol",
    "AnchorRecordProtocol",
    "BackendCompilerProtocol",
    "BeatGridSpec",
    "CameraOpticsSpec",
    "CharacterVoiceBible",
    "ClipCriticProtocol",
    "CreativeModelProfile",
    "CutFramePlan",
    "DefectTrace",
    "DepthPlaneParallaxSpec",
    "EXECUTED_STAGE_STATUSES",
    "FORBIDDEN_BIOMETRIC_ANCHOR_TAGS",
    "KeyframeExecutorProtocol",
    "MasterClock",
    "OPTICS_DEFECT_CODES",
    "PARALLAX_EXPECTED_MOVEMENTS",
    "RepairRouterProtocol",
    "SceneAudioBlueprint",
    "SeedPrunerProtocol",
    "StageExecutionReport",
    "StoryWriterProtocol",
    "StyleContract",
    "TemporalGrid",
    "VALID_CAMERA_MOVEMENTS",
    "VALID_CLOCK_SOURCES",
    "VALID_DEFECT_CODES",
    "VALID_DEPTH_MECHANISMS",
    "VALID_SEVERITY_RANKS",
    "VALID_STAGE_STATUSES",
    "VALID_TEMPORAL_RULES",
    "VideoFinishExecutorProtocol",
    "VoiceSynthesisExecutorProtocol",
    "WorldMemoryProtocol",
    "WorldSnapshotProtocol",
    "summarize_stage_render_status",
]
