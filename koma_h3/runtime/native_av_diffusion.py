"""Thin backward-compatible facade for `koma_h3.runtime.av_diffusion`.

Zero top-level ML imports and zero external daemon calls. Delegates all logic to
modular sub-modules under `koma_h3.runtime.av_diffusion` (with ND-03 offload
error visibility and fp16/bf16 VAE decode dtype configuration).
"""

from __future__ import annotations

from koma_h3.runtime.av_diffusion import (
    NativeDiffusersAVExecutor,
    _StepCacheTransformerProxy,
    _module_available,
    _offload_module,
    _unload_dit_module,
    _unwrap_video_frames,
    _write_video_frames_mp4,
    _write_video_frames_png_strip,
    compute_prompt_pair_cache_key,
    upsample_video_latent_numpy_or_torch,
    verify_wan22_ti2v_5b_channel_contract,
)
from koma_h3.runtime.h3_graph import (
    LatentUpscaleRefineSpec,
    plan_latent_upscale_refine_schedule,
    plan_reference_token_pruning,
)
from koma_h3.wish_brain.shot_director import validate_multishot_i2v_anchor_policy

__all__ = [
    "LatentUpscaleRefineSpec",
    "NativeDiffusersAVExecutor",
    "_StepCacheTransformerProxy",
    "_module_available",
    "_offload_module",
    "_unload_dit_module",
    "_unwrap_video_frames",
    "_write_video_frames_mp4",
    "_write_video_frames_png_strip",
    "compute_prompt_pair_cache_key",
    "plan_latent_upscale_refine_schedule",
    "plan_reference_token_pruning",
    "upsample_video_latent_numpy_or_torch",
    "validate_multishot_i2v_anchor_policy",
    "verify_wan22_ti2v_5b_channel_contract",
]
