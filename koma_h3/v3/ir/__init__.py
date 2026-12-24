# SPDX-License-Identifier: Apache-2.0
"""v3 Typed Shot-Graph IR and SPDX capability registry (pure stdlib)."""

from koma_h3.v3.ir.capabilities import (
    ENGINE_CAPABILITY_REGISTRY,
    LICENSE_POLICIES,
    assert_backend_allowed,
    normalize_region,
    resolve_allowed_backends,
)
from koma_h3.v3.ir.shot_graph_v3 import (
    CADENCE_MODES,
    EDGE_KINDS,
    ENGINE_TIERS,
    STYLE_PRESETS,
    CanonicalAssetLock,
    DependencyEdgeV3,
    DiegeticSignageSpec,
    ShotGraphV3,
    ShotNodeV3,
    StylePresetSpec,
    bridge_to_otio_shot_graph,
    diff_shot_graphs,
    lint_clean_visual_prompt,
    snap_h3_frame_count,
    topological_render_order,
)

__all__ = [
    "CADENCE_MODES",
    "CanonicalAssetLock",
    "DependencyEdgeV3",
    "DiegeticSignageSpec",
    "EDGE_KINDS",
    "ENGINE_CAPABILITY_REGISTRY",
    "ENGINE_TIERS",
    "LICENSE_POLICIES",
    "STYLE_PRESETS",
    "ShotGraphV3",
    "ShotNodeV3",
    "StylePresetSpec",
    "assert_backend_allowed",
    "bridge_to_otio_shot_graph",
    "diff_shot_graphs",
    "lint_clean_visual_prompt",
    "normalize_region",
    "resolve_allowed_backends",
    "snap_h3_frame_count",
    "topological_render_order",
]
