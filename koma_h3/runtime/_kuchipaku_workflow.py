"""Pure-stdlib ComfyUI API graph builder for Qwen-Image-Edit-2511 Kuchipaku mouth cels.

Removes `Lightning-4steps` and `Anime-2000` defaults (native 20-step clean editing by default).
Optional LoRAs remain opt-in when explicitly supplied by the caller.
"""

from __future__ import annotations

import json
import math
from typing import Any


def build_kuchipaku_mouth_edit_workflow(
    *,
    ref_image_filename: str,
    edit_prompt: str,
    seed: int = 20266101,
    width: int = 1344,
    height: int = 768,
    steps: int = 20,
    cfg: float = 3.8,
    shift: float = 3.0,
    unet_name: str = "qwen-image-edit-2511-Q3_K_S.gguf",
    lora_name: str | None = None,
    anime_lora_name: str | None = None,
    anime_lora_strength: float = 0.35,
    angles_lora_name: str | None = None,
    angles_lora_strength: float = 0.85,
    clip_name: str = "qwen_2.5_vl_7b_nvfp4.safetensors",
    vae_name: str = "qwen_image_vae.safetensors",
    filename_prefix: str = "koma_kuchipaku/mouth",
    negative_prompt: str = "",
    sampler_name: str = "euler",
    scheduler: str = "simple",
    lora_strength: float = 1.0,
    use_vae_encode: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build pure-stdlib ComfyUI API graph for Qwen-Image-Edit-2511 mouth/blink cel edits."""
    ref_name = str(ref_image_filename or "").strip()
    if not ref_name:
        raise ValueError("ref_image_filename must be a non-empty filename in ComfyUI input/.")
    prompt_str = str(edit_prompt or "").strip()
    if not prompt_str:
        raise ValueError("edit_prompt must be non-empty.")
    w_i, h_i = int(width), int(height)
    if w_i <= 0 or h_i <= 0 or w_i % 16 != 0 or h_i % 16 != 0:
        raise ValueError(f"Qwen-Image-Edit dimensions must be positive multiples of 16, got {width}x{height}.")
    steps_i = int(steps)
    if steps_i < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")
    cfg_f, shift_f = float(cfg), float(shift)
    if not (math.isfinite(cfg_f) and cfg_f >= 0.0 and math.isfinite(shift_f) and shift_f > 0.0):
        raise ValueError("cfg must be finite >= 0 and shift must be finite > 0.")

    if str(unet_name).lower().endswith(".gguf"):
        unet_loader: dict[str, Any] = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": str(unet_name)}}
    else:
        unet_loader = {"class_type": "UNETLoader", "inputs": {"unet_name": str(unet_name), "weight_dtype": "default"}}

    wf: dict[str, dict[str, Any]] = {"1": unet_loader}
    model_ref: list[Any] = ["1", 0]
    if lora_name is not None and str(lora_name).strip():
        wf["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": str(lora_name).strip(), "strength_model": float(lora_strength)},
        }
        model_ref = ["2", 0]
    if angles_lora_name is not None and str(angles_lora_name).strip():
        wf["2b"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": str(angles_lora_name).strip(), "strength_model": float(angles_lora_strength)},
        }
        model_ref = ["2b", 0]
    if anime_lora_name is not None and str(anime_lora_name).strip():
        wf["2c"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": str(anime_lora_name).strip(), "strength_model": float(anime_lora_strength)},
        }
        model_ref = ["2c", 0]

    wf["3"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model_ref, "shift": shift_f}}
    wf["4"] = {"class_type": "CFGNorm", "inputs": {"model": ["3", 0], "strength": 1.0}}
    wf["5"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": str(clip_name), "type": "qwen_image", "device": "default"}}
    wf["6"] = {"class_type": "VAELoader", "inputs": {"vae_name": str(vae_name)}}
    wf["7"] = {"class_type": "LoadImage", "inputs": {"image": ref_name}}
    wf["8"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["5", 0], "prompt": prompt_str, "vae": ["6", 0], "image1": ["7", 0]}}
    wf["9"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["5", 0], "prompt": str(negative_prompt), "vae": ["6", 0], "image1": ["7", 0]}}
    wf["10"] = (
        {"class_type": "VAEEncode", "inputs": {"pixels": ["7", 0], "vae": ["6", 0]}}
        if use_vae_encode
        else {"class_type": "EmptySD3LatentImage", "inputs": {"width": w_i, "height": h_i, "batch_size": 1}}
    )
    wf["11"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["4", 0], "positive": ["8", 0], "negative": ["9", 0], "latent_image": ["10", 0],
            "seed": int(seed), "steps": steps_i, "cfg": cfg_f,
            "sampler_name": str(sampler_name), "scheduler": str(scheduler), "denoise": 1.0,
        },
    }
    wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["6", 0]}}
    wf["13"] = {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": str(filename_prefix)}}
    json.dumps(wf, ensure_ascii=False, allow_nan=False)
    return wf


__all__ = ["build_kuchipaku_mouth_edit_workflow"]
