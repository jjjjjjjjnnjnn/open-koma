"""Lightweight pure-stdlib previsualization camera & blocking proxies (Apache-2.0)."""

from koma_h3.previs.pill_camera_proxy import (
    DEFAULT_MIN_HUE_GAP_DEG,
    DEFAULT_MIN_RGB_DISTANCE,
    PillCameraProxySpec,
    ProxyActorSpec,
    ProxyCameraKeyframe,
    SetPaletteSpec,
    plan_proxy_camera_path,
    render_pill_proxy_svg,
    validate_disjoint_actor_set_palette,
)

__all__ = [
    "DEFAULT_MIN_HUE_GAP_DEG",
    "DEFAULT_MIN_RGB_DISTANCE",
    "PillCameraProxySpec",
    "ProxyActorSpec",
    "ProxyCameraKeyframe",
    "SetPaletteSpec",
    "plan_proxy_camera_path",
    "render_pill_proxy_svg",
    "validate_disjoint_actor_set_palette",
]
