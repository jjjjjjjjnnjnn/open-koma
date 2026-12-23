"""Thin backward-compatible facade re-exporting `koma_h3.satsuei.compositor` (Apache-2.0)."""

from koma_h3.satsuei.compositor import (
    SUPPORTED_RANGE_HINTS,
    SUPPORTED_SATSUEI_MOODS,
    SatsueiFilmConfig,
    apply_colored_lineart_softening,
    apply_depth_bokeh,
    apply_dual_radius_bloom_and_dust,
    apply_light_wrap,
    apply_satsuei_film_grade,
    compose_satsuei_frame,
    compute_signed_coc_map,
    detect_thin_edge_ink_mask,
    stabilize_frame_temporal_gloss,
)

__all__ = [
    "SUPPORTED_RANGE_HINTS",
    "SUPPORTED_SATSUEI_MOODS",
    "SatsueiFilmConfig",
    "apply_colored_lineart_softening",
    "apply_depth_bokeh",
    "apply_dual_radius_bloom_and_dust",
    "apply_light_wrap",
    "apply_satsuei_film_grade",
    "compose_satsuei_frame",
    "compute_signed_coc_map",
    "detect_thin_edge_ink_mask",
    "stabilize_frame_temporal_gloss",
]
