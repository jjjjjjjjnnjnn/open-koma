# SPDX-License-Identifier: Apache-2.0
"""v3 QA artifact gates (zero top-level heavy imports)."""

from koma_h3.v3.qa.artifact_gates import audit_checkerboard_artifact
from koma_h3.v3.qa.continuity_edit_gate import audit_cross_shot_boundary_metrics, audit_cut_audio_continuity, audit_edit_timeline_continuity
from koma_h3.v3.qa.production_preflight import audit_production_bundle_preflight, build_production_bundle
from koma_h3.v3.qa.real_video_gate import (
    FORBIDDEN_FINAL_VIDEO_SOURCES,
    REAL_VIDEO_DIFFUSION_BACKENDS,
    audit_non_affine_interior_motion,
    audit_video_provenance,
    compile_anti_stiffness_video_prompt,
)

__all__ = [
    "FORBIDDEN_FINAL_VIDEO_SOURCES",
    "REAL_VIDEO_DIFFUSION_BACKENDS",
    "audit_checkerboard_artifact",
    "audit_cross_shot_boundary_metrics",
    "audit_cut_audio_continuity",
    "audit_edit_timeline_continuity",
    "audit_non_affine_interior_motion",
    "audit_production_bundle_preflight",
    "audit_video_provenance",
    "build_production_bundle",
    "compile_anti_stiffness_video_prompt",
]
