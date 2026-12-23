"""Thin backward-compatible facade for multi-shot consistency workflows (Apache-2.0)."""

from koma_h3.runtime._consistency_specs import (
    DEFAULT_HARMONIZER_VAE,
    DEFAULT_NETAYUME_CLIP,
    DEFAULT_NETAYUME_UNET,
    DEFAULT_QWEN_EDIT_CLIP,
    DEFAULT_QWEN_EDIT_UNET,
    DEFAULT_QWEN_EDIT_VAE,
    DualMasterAssetSpec,
    REUSED_PROMPT_DEFECT,
    validate_distinct_shot_motion_prompts,
)
from koma_h3.runtime._consistency_workflows import (
    build_batch_style_harmonizer_workflows,
    build_dual_ref_shot_workflow,
    build_style_harmonizer_img2img_workflow,
)

__all__ = [
    "DEFAULT_HARMONIZER_VAE",
    "DEFAULT_NETAYUME_CLIP",
    "DEFAULT_NETAYUME_UNET",
    "DEFAULT_QWEN_EDIT_CLIP",
    "DEFAULT_QWEN_EDIT_UNET",
    "DEFAULT_QWEN_EDIT_VAE",
    "DualMasterAssetSpec",
    "REUSED_PROMPT_DEFECT",
    "build_batch_style_harmonizer_workflows",
    "build_dual_ref_shot_workflow",
    "build_style_harmonizer_img2img_workflow",
    "validate_distinct_shot_motion_prompts",
]
