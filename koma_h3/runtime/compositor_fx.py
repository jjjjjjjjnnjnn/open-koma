"""Thin backward-compatible facade for post-compositor FX layering (Apache-2.0)."""

from koma_h3.runtime._fx_core import (
    FXLayerSpec,
    MAX_BORDER_LUMA,
    SUPPORTED_FX_KINDS,
    compose_fx_stack,
    compute_border_mean_luma,
)
from koma_h3.runtime._fx_hud_flash import (
    GraphicFlashSpec,
    OpticalHudOverlaySpec,
    SUPPORTED_GRAPHIC_FLASH_STYLES,
    apply_graphic_flash_accent,
    render_optical_hud_overlay,
)
from koma_h3.runtime._fx_packaging_contrast import (
    PackagingOverlayItem,
    PackagingTimelineSpec,
    audit_overlay_pixel_contrast,
    validate_packaging_readability,
    wcag_contrast_ratio,
    wcag_relative_luminance,
)

__all__ = [
    "FXLayerSpec",
    "GraphicFlashSpec",
    "MAX_BORDER_LUMA",
    "OpticalHudOverlaySpec",
    "PackagingOverlayItem",
    "PackagingTimelineSpec",
    "SUPPORTED_FX_KINDS",
    "SUPPORTED_GRAPHIC_FLASH_STYLES",
    "apply_graphic_flash_accent",
    "audit_overlay_pixel_contrast",
    "compose_fx_stack",
    "compute_border_mean_luma",
    "render_optical_hud_overlay",
    "validate_packaging_readability",
    "wcag_contrast_ratio",
    "wcag_relative_luminance",
]
