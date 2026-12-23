"""Modular Stage 2 diffusers AV executor package (zero top-level ML imports)."""

from koma_h3.runtime.av_diffusion.discovery import (
    discover_local_video_models,
    load_diffusers_pipeline,
    load_wan22_gguf_recipe,
)
from koma_h3.runtime.av_diffusion.executor import NativeDiffusersAVExecutor
from koma_h3.runtime.av_diffusion.media import (
    _unwrap_video_frames,
    _write_video_frames_mp4,
    _write_video_frames_png_strip,
    upsample_video_latent_numpy_or_torch,
)
from koma_h3.runtime.av_diffusion.proxy import _StepCacheTransformerProxy
from koma_h3.runtime.av_diffusion.stages import (
    _unload_dit_module,
    run_stage_2a_text_encode,
    run_stage_2b_dit_denoise,
    run_stage_2c_vae_decode,
)
from koma_h3.runtime.av_diffusion.utils import (
    _module_available,
    _offload_module,
    compute_prompt_pair_cache_key,
    resolve_configured_dtype_name,
    verify_wan22_ti2v_5b_channel_contract,
)

__all__ = [
    "NativeDiffusersAVExecutor",
    "_StepCacheTransformerProxy",
    "_module_available",
    "_offload_module",
    "_unload_dit_module",
    "_unwrap_video_frames",
    "_write_video_frames_mp4",
    "_write_video_frames_png_strip",
    "compute_prompt_pair_cache_key",
    "discover_local_video_models",
    "load_diffusers_pipeline",
    "load_wan22_gguf_recipe",
    "resolve_configured_dtype_name",
    "run_stage_2a_text_encode",
    "run_stage_2b_dit_denoise",
    "run_stage_2c_vae_decode",
    "upsample_video_latent_numpy_or_torch",
    "verify_wan22_ti2v_5b_channel_contract",
]
