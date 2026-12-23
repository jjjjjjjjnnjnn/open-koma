"""Clean-room VIDEO.md reverse-engineering probe facade (pure stdlib, Apache-2.0).

Inspired by the open VIDEO.md format and JuneYaooo/rea-video (Apache-2.0).
All parsing, cadence analysis, scaffold rendering, and structural prior
extraction helpers run strictly offline with the Python standard library.
Optional ``ffmpeg`` and ``ffprobe`` binaries are only invoked by the CLI
when probing real media files.
"""

from __future__ import annotations

from koma_h3.reverse._probe_blueprint import export_video_md_blueprint
from koma_h3.reverse._probe_cli import main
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
from koma_h3.reverse._probe_evidence import (
    evaluate_provenance_evidence,
    scan_media_bytes_for_hidden_metadata,
)
from koma_h3.reverse._probe_parsers import (
    detect_24_to_30_cadence,
    extract_structural_priors,
    parse_ffprobe_json,
    parse_scene_cuts,
    parse_volumedetect_silencedetect,
)
from koma_h3.reverse._probe_render import (
    render_layered_video_md_bundle,
    render_video_md_scaffold,
)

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
    "export_video_md_blueprint",
    "build_storyboard_grid_cmd",
    "build_shot_triptych_cmd",
    "build_dense_tiles_cmd",
    "build_whitelist_scrub_cmd",
    "scan_media_bytes_for_hidden_metadata",
    "evaluate_provenance_evidence",
    "extract_structural_priors",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
