"""Guidance anti-slop helpers (STG/APG, safe Turbo cfg=1.0 guard, Video-T1 tree).

Zero top-level torch import. Matches ComfyUI v0.37.0 `APG` and `BasicGuider` /
`CFGGuider` contracts so distilled Turbo workflows never trigger double-branch CFG
blowup or accidental guidance distortion.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class StgConfig:
    """Spatiotemporal Guidance targeting MiniMax-H3's 50-layer DiT."""

    enabled: bool = False
    scale: float = 1.0
    block_indices: tuple[int, ...] = (30, 35, 40)
    sigma_start: float = 1.0
    sigma_end: float = 0.25


@dataclass(frozen=True)
class ApgConfig:
    """Adaptive Projected Guidance matching ComfyUI `comfy_extras/nodes_apg.py`."""

    enabled: bool = False
    eta: float = 1.0
    norm_threshold: float = 5.0
    momentum: float = -0.5


@dataclass(frozen=True)
class GuidanceConfig:
    cfg: float = 1.0
    is_turbo_distilled: bool = True
    use_basic_guider: bool = True
    stg: StgConfig = field(default_factory=StgConfig)
    apg: ApgConfig = field(default_factory=ApgConfig)
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cfg": self.cfg,
            "is_turbo_distilled": self.is_turbo_distilled,
            "use_basic_guider": self.use_basic_guider,
            "stg": asdict(self.stg),
            "apg": asdict(self.apg),
            "warnings": list(self.warnings),
        }


def validate_guidance_for_mode(
    cfg: float,
    *,
    is_turbo_distilled: bool,
    stg_config: StgConfig | None = None,
    apg_config: ApgConfig | None = None,
    allow_distilled_cfg_override: bool = False,
) -> GuidanceConfig:
    """Enforce safe `cfg=1.0` distilled Turbo guard and configure STG/APG cleanly."""
    requested_cfg = max(0.0, float(cfg))
    stg = stg_config or StgConfig(enabled=False)
    apg = apg_config or ApgConfig(enabled=False)
    warnings: list[str] = []

    if is_turbo_distilled and not allow_distilled_cfg_override:
        if abs(requested_cfg - 1.0) > 1e-6:
            warnings.append(f"clamped_distilled_turbo_cfg:{requested_cfg:.2f}->1.00")
            requested_cfg = 1.0
        if stg.enabled:
            warnings.append("disabled_stg_on_distilled_turbo")
            stg = StgConfig(
                enabled=False,
                scale=stg.scale,
                block_indices=stg.block_indices,
                sigma_start=stg.sigma_start,
                sigma_end=stg.sigma_end,
            )
        if apg.enabled:
            warnings.append("disabled_apg_on_distilled_turbo")
            apg = ApgConfig(
                enabled=False,
                eta=apg.eta,
                norm_threshold=apg.norm_threshold,
                momentum=apg.momentum,
            )

    if requested_cfg <= 1.0 + 1e-6:
        if stg.enabled or apg.enabled:
            warnings.append("cfg_le_1_disables_apg_and_stg_branches")
            stg = StgConfig(**{**asdict(stg), "enabled": False})
            apg = ApgConfig(**{**asdict(apg), "enabled": False})
        use_basic = True
    else:
        use_basic = False

    return GuidanceConfig(
        cfg=round(requested_cfg, 4),
        is_turbo_distilled=bool(is_turbo_distilled),
        use_basic_guider=use_basic,
        stg=stg,
        apg=apg,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class NoiseTreeNode:
    node_id: str
    parent_id: str | None
    depth: int
    seed: int
    start_step: int
    end_step: int
    is_leaf: bool
    branch_index: int


def _derive_child_seed(parent_seed: int, depth: int, branch_idx: int, tag: str) -> int:
    digest = hashlib.sha256(f"{int(parent_seed)}:{int(depth)}:{int(branch_idx)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFF


def build_video_t1_noise_tree(
    base_seed: int,
    *,
    branch_factors: tuple[int, ...] = (3, 2),
    total_steps: int = 8,
    split_steps: tuple[int, ...] = (2, 5),
    tag: str = "h3_t1",
) -> list[NoiseTreeNode]:
    """Build deterministic Video-T1 branching noise-tree schedule for early pruning.

    Each node specifies `(start_step, end_step)` and a SHA-256 derived child seed so
    pruners can kill low-scoring early branches before spending full rollout steps.
    """
    steps = max(2, int(total_steps))
    if len(branch_factors) != len(split_steps):
        raise ValueError("branch_factors and split_steps must have equal length")

    boundaries = [0] + sorted(max(1, min(steps - 1, int(s))) for s in split_steps) + [steps]
    nodes: list[NoiseTreeNode] = []
    root = NoiseTreeNode(
        node_id="n0",
        parent_id=None,
        depth=0,
        seed=int(base_seed) & 0x7FFFFFFF,
        start_step=boundaries[0],
        end_step=boundaries[1],
        is_leaf=(len(branch_factors) == 0),
        branch_index=0,
    )
    nodes.append(root)
    frontier = [root]

    for depth_idx, factor in enumerate(branch_factors):
        k = max(1, int(factor))
        s_start = boundaries[depth_idx + 1]
        s_end = boundaries[depth_idx + 2]
        is_leaf = depth_idx == len(branch_factors) - 1
        next_frontier: list[NoiseTreeNode] = []
        for parent in frontier:
            for b in range(k):
                nid = f"{parent.node_id}.{b}"
                child = NoiseTreeNode(
                    node_id=nid,
                    parent_id=parent.node_id,
                    depth=depth_idx + 1,
                    seed=_derive_child_seed(parent.seed, depth_idx + 1, b, tag),
                    start_step=s_start,
                    end_step=s_end,
                    is_leaf=is_leaf,
                    branch_index=b,
                )
                nodes.append(child)
                next_frontier.append(child)
        frontier = next_frontier

    return nodes


def select_noise_tree_survivors(
    candidates: list[NoiseTreeNode],
    scores: dict[str, float],
    *,
    top_k: int = 1,
) -> list[NoiseTreeNode]:
    """Deterministically retain top-K scored branches (tie-break by node_id)."""
    k = max(1, int(top_k))
    scored = [node for node in candidates if node.node_id in scores]
    scored.sort(key=lambda n: (-float(scores[n.node_id]), n.node_id))
    return scored[:k]
