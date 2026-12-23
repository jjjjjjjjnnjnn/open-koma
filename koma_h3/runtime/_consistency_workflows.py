"""Multi-shot dual-ref and style-harmonizer ComfyUI workflow builders (Apache-2.0)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

from koma_h3.runtime._consistency_specs import (
    DEFAULT_HARMONIZER_VAE,
    DEFAULT_NETAYUME_CLIP,
    DEFAULT_NETAYUME_UNET,
    DEFAULT_QWEN_EDIT_CLIP,
    DEFAULT_QWEN_EDIT_UNET,
    DEFAULT_QWEN_EDIT_VAE,
    DualMasterAssetSpec,
    _DEFAULT_NEGATIVE_PROMPT,
    _loader_node_for_unet,
    _normalize_optional_str,
    _parse_extra_loras,
    _require_non_empty_str,
    _validate_dimensions_mult16,
)


def build_dual_ref_shot_workflow(
    *,
    edit_prompt: str,
    ref_image1_filename: str | None = None,
    ref_image2_filename: str | None = None,
    ref_image3_filename: str | None = None,
    master_spec: DualMasterAssetSpec | None = None,
    negative_prompt: str | None = None,
    seed: int = 20266201,
    width: int = 1344,
    height: int = 768,
    steps: int = 20,
    cfg: float = 3.8,
    shift: float = 3.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    unet_name: str = DEFAULT_QWEN_EDIT_UNET,
    clip_name: str = DEFAULT_QWEN_EDIT_CLIP,
    vae_name: str = DEFAULT_QWEN_EDIT_VAE,
    lora_name: str | None = None,
    lora_strength: float = 0.85,
    angles_lora_name: str | None = None,
    angles_lora_strength: float = 0.85,
    anime_lora_name: str | None = None,
    anime_lora_strength: float = 0.35,
    extra_loras: Sequence[Mapping[str, Any] | tuple[str, float] | str] | None = None,
    filename_prefix: str = "koma_multishot/dual_ref",
) -> dict[str, dict[str, Any]]:
    """Build native 16-20 step `Qwen-Image-Edit-2511` dual-reference ComfyUI workflow."""
    if isinstance(steps, bool) or not (16 <= int(steps) <= 20):
        raise ValueError(f"Dual-ref Qwen-Image-Edit-2511 workflow requires steps in [16, 20], got {steps!r}.")
    if isinstance(cfg, bool) or isinstance(shift, bool) or isinstance(seed, bool):
        raise ValueError("cfg, shift, and seed must not be bool.")
    cfg_f, shift_f = float(cfg), float(shift)
    if not (math.isfinite(cfg_f) and cfg_f > 0.0 and math.isfinite(shift_f) and shift_f > 0.0):
        raise ValueError(f"cfg and shift must be finite > 0, got cfg={cfg!r}, shift={shift!r}.")
    w_i, h_i = _validate_dimensions_mult16(width, height, "Qwen-Image-Edit-2511")
    safe_loras = _parse_extra_loras(
        lora_name=lora_name, lora_strength=lora_strength,
        angles_lora_name=angles_lora_name, angles_lora_strength=angles_lora_strength,
        anime_lora_name=anime_lora_name, anime_lora_strength=anime_lora_strength,
        extra_loras=extra_loras,
    )
    ref1 = _require_non_empty_str(ref_image1_filename, "ref_image1_filename") if ref_image1_filename is not None else (str(master_spec.char_master_path).strip() if master_spec is not None else _require_non_empty_str(None, "ref_image1_filename"))
    ref2 = _require_non_empty_str(ref_image2_filename, "ref_image2_filename") if ref_image2_filename is not None else (str(master_spec.env_master_path).strip() if master_spec is not None else _require_non_empty_str(None, "ref_image2_filename"))
    ref3 = _normalize_optional_str(ref_image3_filename, "ref_image3_filename") if ref_image3_filename is not None else (str(master_spec.prop_ref_path).strip() if (master_spec is not None and master_spec.prop_ref_path is not None) else None)
    raw_prompt = _require_non_empty_str(edit_prompt, "edit_prompt")
    pos_prompt = master_spec.compose_shot_prompt(raw_prompt) if master_spec is not None else raw_prompt
    neg_prompt = str(negative_prompt) if negative_prompt is not None else (master_spec.negative_anchor if master_spec is not None else _DEFAULT_NEGATIVE_PROMPT)

    wf: dict[str, dict[str, Any]] = {"1": _loader_node_for_unet(unet_name)}
    model_ref: list[Any] = ["1", 0]
    for idx, (safe_lora, safe_strength) in enumerate(safe_loras):
        nid = "2" if idx == 0 else f"2_{idx + 1}"
        wf[nid] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": safe_lora, "strength_model": safe_strength}}
        model_ref = [nid, 0]
    wf["3"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model_ref, "shift": shift_f}}
    wf["4"] = {"class_type": "CFGNorm", "inputs": {"model": ["3", 0], "strength": 1.0}}
    wf["5"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": _require_non_empty_str(clip_name, "clip_name"), "type": "qwen_image", "device": "default"}}
    wf["6"] = {"class_type": "VAELoader", "inputs": {"vae_name": _require_non_empty_str(vae_name, "vae_name")}}
    wf["7"] = {"class_type": "LoadImage", "inputs": {"image": ref1}}
    wf["7b"] = {"class_type": "LoadImage", "inputs": {"image": ref2}}
    pos_in: dict[str, Any] = {"clip": ["5", 0], "prompt": pos_prompt, "vae": ["6", 0], "image1": ["7", 0], "image2": ["7b", 0]}
    neg_in: dict[str, Any] = {"clip": ["5", 0], "prompt": neg_prompt, "vae": ["6", 0], "image1": ["7", 0], "image2": ["7b", 0]}
    if ref3 is not None:
        wf["7c"] = {"class_type": "LoadImage", "inputs": {"image": ref3}}
        pos_in["image3"] = neg_in["image3"] = ["7c", 0]
    wf["8"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos_in}
    wf["9"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg_in}
    wf["10"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": w_i, "height": h_i, "batch_size": 1}}
    wf["11"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["4", 0], "positive": ["8", 0], "negative": ["9", 0], "latent_image": ["10", 0],
            "seed": int(seed), "steps": int(steps), "cfg": cfg_f,
            "sampler_name": _require_non_empty_str(sampler_name, "sampler_name"),
            "scheduler": _require_non_empty_str(scheduler, "scheduler"), "denoise": 1.0,
        },
    }
    wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["6", 0]}}
    wf["13"] = {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": _require_non_empty_str(filename_prefix, "filename_prefix")}}
    json.dumps(wf, ensure_ascii=False, allow_nan=False)
    return wf


def build_style_harmonizer_img2img_workflow(
    *,
    input_image_filename: str,
    positive_prompt: str,
    negative_prompt: str = _DEFAULT_NEGATIVE_PROMPT,
    seed: int = 20266301,
    steps: int = 26,
    cfg: float = 4.2,
    shift: float = 6.0,
    denoise: float = 0.24,
    sampler_name: str = "res_multistep",
    scheduler: str = "linear_quadratic",
    system_prompt: str = "superior",
    unet_name: str = DEFAULT_NETAYUME_UNET,
    clip_name: str = DEFAULT_NETAYUME_CLIP,
    vae_name: str = DEFAULT_HARMONIZER_VAE,
    filename_prefix: str = "koma_multishot/harmonized",
) -> dict[str, dict[str, Any]]:
    """Build `NetaYumev4` + `gemma_2_2b_fp16` + `FLUX_Anime_VAE_B2` img2img harmonizer workflow."""
    in_name = _require_non_empty_str(input_image_filename, "input_image_filename")
    pos_str = _require_non_empty_str(positive_prompt, "positive_prompt")
    if system_prompt not in ("superior", "alignment"):
        raise ValueError(f"CLIPTextEncodeLumina2 system_prompt must be 'superior' or 'alignment', got {system_prompt!r}.")
    if isinstance(steps, bool) or not (24 <= int(steps) <= 28):
        raise ValueError(f"Style harmonizer steps must be in [24, 28], got {steps!r}.")
    if isinstance(denoise, bool) or isinstance(cfg, bool) or isinstance(shift, bool) or isinstance(seed, bool):
        raise ValueError("denoise, cfg, shift, and seed must not be bool.")
    denoise_f, cfg_f, shift_f = float(denoise), float(cfg), float(shift)
    if not (math.isfinite(denoise_f) and 0.0 < denoise_f <= 0.5):
        raise ValueError(f"Style harmonizer denoise must be finite in (0.0, 0.5], got {denoise!r}.")
    if not (math.isfinite(cfg_f) and cfg_f > 0.0 and math.isfinite(shift_f) and shift_f > 0.0):
        raise ValueError(f"cfg and shift must be finite > 0, got cfg={cfg!r}, shift={shift!r}.")
    wf: dict[str, dict[str, Any]] = {
        "1": _loader_node_for_unet(unet_name),
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": shift_f}},
        "3": {"class_type": "RenormCFG", "inputs": {"model": ["2", 0], "cfg_trunc": 100.0, "renorm_cfg": 1.0}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": _require_non_empty_str(clip_name, "clip_name"), "type": "lumina2", "device": "default"}},
        "5": {"class_type": "CLIPTextEncodeLumina2", "inputs": {"system_prompt": system_prompt, "user_prompt": pos_str, "clip": ["4", 0]}},
        "6": {"class_type": "CLIPTextEncodeLumina2", "inputs": {"system_prompt": system_prompt, "user_prompt": str(negative_prompt), "clip": ["4", 0]}},
        "7": {"class_type": "LoadImage", "inputs": {"image": in_name}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": _require_non_empty_str(vae_name, "vae_name")}},
        "9": {"class_type": "VAEEncode", "inputs": {"pixels": ["7", 0], "vae": ["8", 0]}},
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["9", 0],
                "seed": int(seed), "steps": int(steps), "cfg": cfg_f,
                "sampler_name": _require_non_empty_str(sampler_name, "sampler_name"),
                "scheduler": _require_non_empty_str(scheduler, "scheduler"), "denoise": denoise_f,
            },
        },
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["8", 0]}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": _require_non_empty_str(filename_prefix, "filename_prefix")}},
    }
    json.dumps(wf, ensure_ascii=False, allow_nan=False)
    return wf


def build_batch_style_harmonizer_workflows(
    keyframe_filenames: Sequence[str],
    *,
    positive_prompt: str,
    negative_prompt: str = _DEFAULT_NEGATIVE_PROMPT,
    seed: int = 20266301,
    steps: int = 26,
    cfg: float = 4.2,
    shift: float = 6.0,
    denoise: float = 0.24,
    sampler_name: str = "res_multistep",
    scheduler: str = "linear_quadratic",
    system_prompt: str = "superior",
    unet_name: str = DEFAULT_NETAYUME_UNET,
    clip_name: str = DEFAULT_NETAYUME_CLIP,
    vae_name: str = DEFAULT_HARMONIZER_VAE,
    filename_prefix_root: str = "koma_multishot/harmonized",
) -> list[dict[str, dict[str, Any]]]:
    """Build identical-style `NetaYumev4` img2img harmonizer graphs for every shot keyframe."""
    items = list(keyframe_filenames or ())
    if not items:
        raise ValueError("keyframe_filenames must contain at least one keyframe filename.")
    root = _require_non_empty_str(filename_prefix_root, "filename_prefix_root")
    return [
        build_style_harmonizer_img2img_workflow(
            input_image_filename=fname, positive_prompt=positive_prompt, negative_prompt=negative_prompt,
            seed=seed, steps=steps, cfg=cfg, shift=shift, denoise=denoise,
            sampler_name=sampler_name, scheduler=scheduler, system_prompt=system_prompt,
            unet_name=unet_name, clip_name=clip_name, vae_name=vae_name,
            filename_prefix=f"{root}/shot_{idx + 1:02d}",
        )
        for idx, fname in enumerate(items)
    ]


__all__ = [
    "build_batch_style_harmonizer_workflows",
    "build_dual_ref_shot_workflow",
    "build_style_harmonizer_img2img_workflow",
]
