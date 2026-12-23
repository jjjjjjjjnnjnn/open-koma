"""Thin backward-compatible facade delegating to `koma_h3.satsuei.canonical_upscale` (Apache-2.0)."""

from pathlib import Path
from typing import Any

from koma_h3.runtime.h3_graph import TRUE_PEAK_LIMIT_DBFS
from koma_h3.satsuei.canonical_upscale import (
    RESOLUTION_TIERS,
    _estimate_max_frame_offset,
    apply_satsuei_4k_polish_frame,
    blend_upscaled_with_lanczos,
    build_4k_crop_ab_sheet,
    build_lossless_poster_prepend_plan,
    build_real_cugan_upscale_workflow,
    build_seedvr2_upscale_workflow,
    resolve_target_resolution,
    resolve_upscale_torch_dtype,
    upscale_to_target,
    upscale_video_real_cugan_streaming as _impl_streaming,
)


def upscale_video_real_cugan_streaming(
    input_mp4: str | Path,
    output_mp4: str | Path,
    *,
    model_path: str | Path | None = None,
    target_width: int = 3840,
    target_height: int = 2160,
    tile: int = 512,
    overlap: int = 32,
    passes: int = 2,
    satsuei_polish: bool = True,
    audio_limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS,
    crf: int = 16,
    use_gpu: bool = True,
    prefer_dtype: str = "auto",
    lanczos_detail_blend: float = 0.0,
) -> dict[str, Any]:
    """Delegate streaming Real-CUGAN upscale while preserving static canvas keys."""
    out = _impl_streaming(
        input_mp4,
        output_mp4,
        model_path=model_path,
        target_width=target_width,
        target_height=target_height,
        tile=tile,
        overlap=overlap,
        passes=passes,
        satsuei_polish=satsuei_polish,
        audio_limit_dbfs=audio_limit_dbfs,
        crf=crf,
        use_gpu=use_gpu,
        prefer_dtype=prefer_dtype,
        lanczos_detail_blend=lanczos_detail_blend,
    )
    return {
        **out,
        "intermediate_canvas": out["intermediate_canvas"],
        "target_canvas": out["target_canvas"],
    }


__all__ = [
    "RESOLUTION_TIERS",
    "_estimate_max_frame_offset",
    "apply_satsuei_4k_polish_frame",
    "blend_upscaled_with_lanczos",
    "build_4k_crop_ab_sheet",
    "build_lossless_poster_prepend_plan",
    "build_real_cugan_upscale_workflow",
    "build_seedvr2_upscale_workflow",
    "resolve_target_resolution",
    "resolve_upscale_torch_dtype",
    "upscale_to_target",
    "upscale_video_real_cugan_streaming",
]
