# SPDX-License-Identifier: Apache-2.0
"""Tier-3 hybrid anime VFX overlays and reference collage builders for open-koma v3."""

from __future__ import annotations

from koma_h3.v3.satsuei.anime_vfx_overlay import (
    apply_anime_speed_lines,
    apply_impact_frame_and_hitstop,
    build_storyboard_collage_ref,
    render_diegetic_signage_overlay,
)
from koma_h3.v3.satsuei.cel_satsuei_v3 import (
    CelSatsueiConfig,
    apply_cel_speckle_scrub,
    apply_directional_irotresu_and_para,
    apply_ending_breath_fade,
    apply_saturation_ceiling,
)
from koma_h3.v3.satsuei.homography_satsuei import (
    apply_linear_satsuei_grade,
    composite_warped_signage,
    order_quad_corners,
    solve_homography_4pt,
    warp_rgba_homography,
)

__all__ = [
    "CelSatsueiConfig",
    "apply_anime_speed_lines",
    "apply_cel_speckle_scrub",
    "apply_directional_irotresu_and_para",
    "apply_ending_breath_fade",
    "apply_impact_frame_and_hitstop",
    "apply_linear_satsuei_grade",
    "apply_saturation_ceiling",
    "build_storyboard_collage_ref",
    "composite_warped_signage",
    "order_quad_corners",
    "render_diegetic_signage_overlay",
    "solve_homography_4pt",
    "warp_rgba_homography",
]
