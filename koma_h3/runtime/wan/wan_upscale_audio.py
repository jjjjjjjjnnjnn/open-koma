"""Wan upscaler attachments (SeedVR2 `chunking_mode='auto'`) & `WanInfiniteTalkToVideo` hook.

Zero heavy top-level imports. Pure-stdlib ComfyUI API graph helpers.
"""

from __future__ import annotations

import json
import math
from typing import Any

from koma_h3.runtime.h3_graph import _GraphBuilder

SUPPORTED_WAN_UPSCALERS = ("none", "real_cugan", "seedvr2")


def _align_4n1(n: int) -> int:
    count = max(1, int(n))
    rem = (count - 1) % 4
    return count if rem == 0 else count + (4 - rem)


def _attach_wan_upscaler(
    gb: _GraphBuilder,
    images_ref: list[Any],
    loaders: dict[str, Any],
    *,
    upscaler: str,
    target_width: int,
    target_height: int,
    real_cugan_passes: int = 2,
    seedvr2_chunking_mode: str = "auto",
    seedvr2_frames_per_chunk: int | None = None,
    seedvr2_temporal_overlap: int = 1,
    seedvr2_steps: int = 1,
    seedvr2_color_correction: str = "lab",
    seed: int = 42,
) -> list[Any]:
    """Attach optional Real-CUGAN or SeedVR2 (`chunking_mode='auto'` default) upscaler nodes."""
    choice = str(upscaler or "none").strip().lower()
    if choice in ("", "none"):
        return images_ref
    if choice not in SUPPORTED_WAN_UPSCALERS:
        raise ValueError(f"Unsupported Wan upscaler {upscaler!r}; expected one of {SUPPORTED_WAN_UPSCALERS}")

    if choice == "real_cugan":
        cugan = loaders["real_cugan_2x"]
        model_id = gb.add(cugan["loader"], {"model_name": cugan["filename"]}, title="Load Real-CUGAN 2x")
        cur_ref = images_ref
        for idx in range(max(1, int(real_cugan_passes))):
            up_id = gb.add(
                "ImageUpscaleWithModel",
                {"upscale_model": [model_id, 0], "image": cur_ref},
                title=f"Real-CUGAN Upscale Pass {idx + 1}",
            )
            cur_ref = [up_id, 0]
        scaled_id = gb.add(
            "ImageScale",
            {"image": cur_ref, "upscale_method": "lanczos", "width": int(target_width), "height": int(target_height), "crop": "center"},
            title="Scale to 4K Target",
        )
        return [scaled_id, 0]

    if seedvr2_color_correction not in ("lab", "wavelet", "adain", "none"):
        raise ValueError(f"Unsupported seedvr2_color_correction: {seedvr2_color_correction!r}")
    mode = str(seedvr2_chunking_mode or "auto").strip().lower()
    if mode not in ("auto", "manual"):
        raise ValueError(f"Unsupported seedvr2_chunking_mode {seedvr2_chunking_mode!r}; expected auto|manual.")

    chunk_inputs: dict[str, Any] = {
        "latent": [],
        "temporal_overlap": max(0, int(seedvr2_temporal_overlap)),
    }
    if seedvr2_frames_per_chunk is not None:
        chunk_inputs["chunking_mode"] = "manual"
        chunk_inputs["chunking_mode.frames_per_chunk"] = _align_4n1(seedvr2_frames_per_chunk)
    elif mode == "manual":
        raise ValueError("seedvr2_chunking_mode='manual' requires explicit seedvr2_frames_per_chunk.")
    else:
        chunk_inputs["chunking_mode"] = "auto"

    s_dit, s_vae = loaders["seedvr2_dit"], loaders["seedvr2_vae"]
    s_dit_inputs: dict[str, Any] = {"unet_name": s_dit["filename"]}
    if s_dit["loader"] == "UNETLoader":
        s_dit_inputs["weight_dtype"] = s_dit.get("weight_dtype", "default")
    s_dit_id = gb.add(s_dit["loader"], s_dit_inputs, title="Load SeedVR2 DiT")
    s_vae_id = gb.add(s_vae["loader"], {"vae_name": s_vae["filename"]}, title="Load SeedVR2 VAE")
    scale_id = gb.add(
        "ImageScale",
        {"image": images_ref, "upscale_method": "lanczos", "width": int(target_width), "height": int(target_height), "crop": "center"},
        title="SeedVR2 Resize to Target",
    )
    prep_id = gb.add("SeedVR2Preprocess", {"resized_images": [scale_id, 0]}, title="SeedVR2Preprocess")
    enc_id = gb.add("VAEEncode", {"pixels": [prep_id, 0], "vae": [s_vae_id, 0]}, title="SeedVR2 VAEEncode")
    chunk_inputs["latent"] = [enc_id, 0]
    chunk_id = gb.add("SeedVR2TemporalChunk", chunk_inputs, title="SeedVR2TemporalChunk")
    cond_id = gb.add("SeedVR2Conditioning", {"model": [s_dit_id, 0], "vae_conditioning": [chunk_id, 0]}, title="SeedVR2Conditioning")
    ks_id = gb.add(
        "KSampler",
        {
            "model": [s_dit_id, 0], "seed": int(seed), "steps": max(1, int(seedvr2_steps)),
            "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
            "positive": [cond_id, 0], "negative": [cond_id, 1], "latent_image": [chunk_id, 0], "denoise": 1.0,
        },
        title="SeedVR2 KSampler",
    )
    merge_id = gb.add("SeedVR2TemporalMerge", {"latents": [ks_id, 0], "temporal_overlap": [chunk_id, 1]}, title="SeedVR2TemporalMerge")
    dec_id = gb.add(
        "VAEDecodeTiled",
        {"samples": [merge_id, 0], "vae": [s_vae_id, 0], "tile_size": 512, "overlap": 64, "temporal_size": 8, "temporal_overlap": 4},
        title="SeedVR2 VAEDecodeTiled",
    )
    post_id = gb.add(
        "SeedVR2PostProcessing",
        {"images": [dec_id, 0], "original_resized_images": [scale_id, 0], "color_correction_method": seedvr2_color_correction},
        title="SeedVR2PostProcessing",
    )
    return [post_id, 0]


def build_wan_infinite_talk_hook(
    *,
    audio_filename: str,
    width: int = 832,
    height: int = 480,
    length: int = 81,
    audio_weight: float = 1.0,
    motion_frame_count: int = 9,
    audio_encoder_model: str = "wav2vec2_chinese_base_fp16.safetensors",
) -> dict[str, Any]:
    """Return a declarative pure-stdlib `WanInfiniteTalkToVideo` hook specification."""
    af = str(audio_filename or "").strip()
    if not af:
        raise ValueError("audio_filename must be non-empty for WanInfiniteTalkToVideo.")
    aw = float(audio_weight)
    if not (math.isfinite(aw) and 0.0 <= aw <= 2.0):
        raise ValueError(f"audio_weight must be finite in [0.0, 2.0], got {audio_weight!r}.")
    spec = {
        "node_class": "WanInfiniteTalkToVideo",
        "audio_filename": af,
        "audio_encoder_model": str(audio_encoder_model),
        "width": int(width),
        "height": int(height),
        "length": _align_4n1(length),
        "audio_weight": round(aw, 4),
        "motion_frame_count": max(1, int(motion_frame_count)),
        "license": "Apache-2.0",
    }
    json.dumps(spec, allow_nan=False)
    return spec


def attach_wan_infinite_talk_to_workflow(
    gb: _GraphBuilder,
    *,
    audio_filename: str,
    positive_ref: list[Any],
    negative_ref: list[Any],
    vae_ref: list[Any],
    width: int,
    height: int,
    length: int,
    audio_weight: float = 1.0,
    audio_encoder_model: str = "wav2vec2_chinese_base_fp16.safetensors",
) -> str:
    """Attach `LoadAudio` + `AudioEncoderLoader` + `WanInfiniteTalkToVideo` nodes to a graph."""
    hook = build_wan_infinite_talk_hook(
        audio_filename=audio_filename, width=width, height=height, length=length,
        audio_weight=audio_weight, audio_encoder_model=audio_encoder_model,
    )
    aud_id = gb.add("LoadAudio", {"audio": hook["audio_filename"]}, title="InfiniteTalk Audio")
    enc_id = gb.add("AudioEncoderLoader", {"audio_encoder_name": hook["audio_encoder_model"]}, title="Load Audio Encoder")
    emb_id = gb.add("AudioEncoderEncode", {"audio_encoder": [enc_id, 0], "audio": [aud_id, 0]}, title="Encode Audio")
    return gb.add(
        "WanInfiniteTalkToVideo",
        {
            "positive": positive_ref,
            "negative": negative_ref,
            "vae": vae_ref,
            "audio_encoder_output": [emb_id, 0],
            "width": hook["width"],
            "height": hook["height"],
            "length": hook["length"],
            "audio_weight": hook["audio_weight"],
            "motion_frame_count": hook["motion_frame_count"],
        },
        title="WanInfiniteTalkToVideo",
    )


__all__ = [
    "SUPPORTED_WAN_UPSCALERS",
    "_attach_wan_upscaler",
    "attach_wan_infinite_talk_to_workflow",
    "build_wan_infinite_talk_hook",
]
