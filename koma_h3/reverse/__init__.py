"""Clean-room VIDEO.md reverse-engineering probe and structural prior extractor."""

from koma_h3.reverse._probe_commands import (
    build_dense_tiles_cmd,
    build_shot_triptych_cmd,
    build_storyboard_grid_cmd,
    build_whitelist_scrub_cmd,
)
from koma_h3.reverse._probe_common import (
    AI_EDIT_KINDS_7,
    EVIDENCE_CONFIDENCE_TIERS,
    LICENSE_GUARD_TAG,
    TRANSITION_KINDS_10,
    VISUAL_TAXONOMY_11,
    sanitize_source_label,
)
from koma_h3.reverse._probe_evidence import evaluate_provenance_evidence, scan_media_bytes_for_hidden_metadata
from koma_h3.reverse._probe_parsers import (
    detect_24_to_30_cadence,
    extract_structural_priors,
    parse_ffprobe_json,
    parse_scene_cuts,
    parse_volumedetect_silencedetect,
)
from koma_h3.reverse._probe_render import render_layered_video_md_bundle, render_video_md_scaffold

__all__ = [
    "VISUAL_TAXONOMY_11",
    "AI_EDIT_KINDS_7",
    "TRANSITION_KINDS_10",
    "EVIDENCE_CONFIDENCE_TIERS",
    "LICENSE_GUARD_TAG",
    "sanitize_source_label",
    "parse_ffprobe_json",
    "parse_volumedetect_silencedetect",
    "parse_scene_cuts",
    "detect_24_to_30_cadence",
    "render_video_md_scaffold",
    "render_layered_video_md_bundle",
    "build_storyboard_grid_cmd",
    "build_shot_triptych_cmd",
    "build_dense_tiles_cmd",
    "build_whitelist_scrub_cmd",
    "scan_media_bytes_for_hidden_metadata",
    "evaluate_provenance_evidence",
    "extract_structural_priors",
]
