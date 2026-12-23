"""Multi-shot character/environment consistency workflows for ComfyUI.

Pure stdlib at module level. Zero top-level torch, diffusers, cv2, scipy, or PIL imports.
Provides:
  - `DualMasterAssetSpec`: validated dual-master (character + environment) reference contract.
  - `build_dual_ref_shot_workflow`: native 16-20 step `Qwen-Image-Edit-2511` multi-ref graph
    strictly forbidding `Lightning-4steps` and `Anime-2000` LoRAs.
  - `build_style_harmonizer_img2img_workflow`: `NetaYumev4` + `gemma_2_2b_fp16` +
    `FLUX_Anime_VAE_B2` img2img unification pass (`denoise=0.24`, `steps=24..28`).
  - `validate_distinct_shot_motion_prompts`: guards against reused motion prompts or cache keys.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_QWEN_EDIT_UNET = "qwen-image-edit-2511-Q3_K_S.gguf"
DEFAULT_QWEN_EDIT_CLIP = "qwen_2.5_vl_7b_nvfp4.safetensors"
DEFAULT_QWEN_EDIT_VAE = "qwen_image_vae.safetensors"

DEFAULT_NETAYUME_UNET = "NetaYumev4_unet-Q8_0.gguf"
DEFAULT_NETAYUME_CLIP = "gemma_2_2b_fp16.safetensors"
DEFAULT_HARMONIZER_VAE = "FLUX_Anime_VAE_B2.safetensors"

_FORBIDDEN_DUAL_REF_LORA_SUBSTRINGS: tuple[str, ...] = (
    "lightning-4steps",
    "lightning_4steps",
    "lightning4steps",
    "lightning",
    "4steps",
    "4-step",
    "4_step",
    "anime-2000",
    "anime_2000",
    "anime2000",
)

_DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, deformed hands, extra fingers, duplicate face, "
    "character outfit change, background swap, thick black outlines, washed out haze, "
    "subtitles, captions, speech bubbles, text overlays, watermark"
)

REUSED_PROMPT_DEFECT = "reused_identical_motion_prompt"


def _require_non_empty_str(value: Any, name: str) -> str:
    if value is None:
        raise ValueError(f"{name} must be a non-empty string, got None.")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{name} must be a non-empty string.")
    return text


def _normalize_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        raise ValueError(f"{name} must be None or a non-empty string.")
    return text


def _validate_dimensions_mult16(width: int, height: int, label: str) -> tuple[int, int]:
    if isinstance(width, bool) or isinstance(height, bool):
        raise ValueError(f"{label} dimensions must be integers, not bool.")
    w_i, h_i = int(width), int(height)
    if w_i <= 0 or h_i <= 0 or w_i % 16 != 0 or h_i % 16 != 0:
        raise ValueError(f"{label} dimensions must be positive multiples of 16, got {width}x{height}.")
    return w_i, h_i


def _loader_node_for_unet(unet_name: str, *, weight_dtype: str = "default") -> dict[str, Any]:
    name = _require_non_empty_str(unet_name, "unet_name")
    if name.lower().endswith(".gguf"):
        return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": name}}
    return {
        "class_type": "UNETLoader",
        "inputs": {"unet_name": name, "weight_dtype": str(weight_dtype)},
    }


def _assert_dual_ref_lora_allowed(lora_name: str) -> str:
    name = _require_non_empty_str(lora_name, "lora_name")
    low = name.lower()
    for token in _FORBIDDEN_DUAL_REF_LORA_SUBSTRINGS:
        if token in low:
            raise ValueError(
                f"Forbidden LoRA {name!r} matched {token!r}: dual-ref Qwen-Image-Edit-2511 "
                "workflows strictly forbid Lightning-4steps and Anime-2000 LoRAs."
            )
    return name


def _parse_extra_loras(
    *,
    lora_name: str | None,
    lora_strength: float,
    angles_lora_name: str | None,
    angles_lora_strength: float,
    anime_lora_name: str | None,
    anime_lora_strength: float,
    extra_loras: Sequence[Mapping[str, Any] | tuple[str, float] | str] | None,
) -> list[tuple[str, float]]:
    chain: list[tuple[str, float]] = []

    def _push(raw_name: str, raw_strength: float) -> None:
        safe_name = _assert_dual_ref_lora_allowed(raw_name)
        if isinstance(raw_strength, bool):
            raise ValueError(f"LoRA strength for {safe_name!r} must be numeric, not bool.")
        s_f = float(raw_strength)
        if not (math.isfinite(s_f) and 0.0 <= s_f <= 2.0):
            raise ValueError(f"LoRA strength for {safe_name!r} must be finite in [0.0, 2.0], got {raw_strength!r}.")
        chain.append((safe_name, s_f))

    if lora_name is not None:
        _push(str(lora_name), lora_strength)
    if angles_lora_name is not None:
        _push(str(angles_lora_name), angles_lora_strength)
    if anime_lora_name is not None:
        _push(str(anime_lora_name), anime_lora_strength)

    if extra_loras is not None:
        for idx, entry in enumerate(extra_loras):
            if isinstance(entry, str):
                _push(entry, 0.75)
            elif isinstance(entry, Mapping):
                if "lora_name" not in entry and "name" not in entry:
                    raise ValueError(f"extra_loras[{idx}] mapping must include 'lora_name' or 'name'.")
                name = str(entry.get("lora_name", entry.get("name", "")))
                strength = entry.get("strength_model", entry.get("strength", 0.75))
                _push(name, strength)
            elif isinstance(entry, (tuple, list)) and len(entry) == 2:
                _push(str(entry[0]), entry[1])
            else:
                raise ValueError(
                    f"extra_loras[{idx}] must be str, (name, strength), or mapping, got {entry!r}."
                )
    return chain


@dataclass(frozen=True)
class DualMasterAssetSpec:
    """Validated dual-master (character + environment) reference anchor specification."""

    char_master_path: str
    char_prompt_anchor: str
    env_master_path: str
    env_prompt_anchor: str
    lighting_palette_signature: str
    prop_ref_path: str | None = None
    prop_prompt_anchor: str | None = None
    negative_anchor: str = _DEFAULT_NEGATIVE_PROMPT
    char_id: str = "CHAR_master"
    env_id: str = "ENV_master"

    def __post_init__(self) -> None:
        char_path = _require_non_empty_str(self.char_master_path, "char_master_path")
        char_anchor = _require_non_empty_str(self.char_prompt_anchor, "char_prompt_anchor")
        env_path = _require_non_empty_str(self.env_master_path, "env_master_path")
        env_anchor = _require_non_empty_str(self.env_prompt_anchor, "env_prompt_anchor")
        lighting_sig = _require_non_empty_str(self.lighting_palette_signature, "lighting_palette_signature")
        prop_path = _normalize_optional_str(self.prop_ref_path, "prop_ref_path")
        prop_anchor = _normalize_optional_str(self.prop_prompt_anchor, "prop_prompt_anchor")
        neg = str(self.negative_anchor or "").strip()
        char_id = _require_non_empty_str(self.char_id, "char_id")
        env_id = _require_non_empty_str(self.env_id, "env_id")

        object.__setattr__(self, "char_master_path", char_path)
        object.__setattr__(self, "char_prompt_anchor", char_anchor)
        object.__setattr__(self, "env_master_path", env_path)
        object.__setattr__(self, "env_prompt_anchor", env_anchor)
        object.__setattr__(self, "lighting_palette_signature", lighting_sig)
        object.__setattr__(self, "prop_ref_path", prop_path)
        object.__setattr__(self, "prop_prompt_anchor", prop_anchor)
        object.__setattr__(self, "negative_anchor", neg)
        object.__setattr__(self, "char_id", char_id)
        object.__setattr__(self, "env_id", env_id)
        json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    def compose_shot_prompt(self, shot_action_prompt: str, *, camera_note: str = "") -> str:
        """Merge dual-master anchors and lighting signature with shot-specific action."""
        action = _require_non_empty_str(shot_action_prompt, "shot_action_prompt")
        parts = [
            f"Preserve character from image1 ({self.char_id}): {self.char_prompt_anchor}.",
            f"Preserve environment from image2 ({self.env_id}): {self.env_prompt_anchor}.",
        ]
        if self.prop_prompt_anchor is not None:
            parts.append(f"Preserve prop from image3: {self.prop_prompt_anchor}.")
        parts.append(f"Lighting & palette signature: {self.lighting_palette_signature}.")
        cam = str(camera_note or "").strip()
        if cam:
            parts.append(f"Framing: {cam}.")
        parts.append(f"Shot action: {action}.")
        parts.append("No subtitles, no captions, no speech bubbles, no text overlays, no watermark.")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "char_master_path": self.char_master_path,
            "char_prompt_anchor": self.char_prompt_anchor,
            "env_master_path": self.env_master_path,
            "env_prompt_anchor": self.env_prompt_anchor,
            "lighting_palette_signature": self.lighting_palette_signature,
            "prop_ref_path": self.prop_ref_path,
            "prop_prompt_anchor": self.prop_prompt_anchor,
            "negative_anchor": self.negative_anchor,
            "char_id": self.char_id,
            "env_id": self.env_id,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def _ref_filename(path_or_name: str | Path) -> str:
    return str(path_or_name).strip()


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
    """Build native 16-20 step `Qwen-Image-Edit-2511` dual-reference ComfyUI workflow.

    Maps `image1=CHAR_master`, `image2=ENV_master`, optional `image3=prop/continuity ref`.
    Strictly forbids `Lightning-4steps` and `Anime-2000` LoRAs (raises `ValueError`).
    """
    if isinstance(steps, bool):
        raise ValueError(f"steps must be an int in [16, 20], got {steps!r}.")
    steps_i = int(steps)
    if not (16 <= steps_i <= 20):
        raise ValueError(
            f"Dual-ref Qwen-Image-Edit-2511 workflow requires steps in [16, 20], got {steps_i}."
        )
    if isinstance(cfg, bool) or isinstance(shift, bool):
        raise ValueError("cfg and shift must be numeric, not bool.")
    cfg_f = float(cfg)
    shift_f = float(shift)
    if not (math.isfinite(cfg_f) and cfg_f > 0.0 and math.isfinite(shift_f) and shift_f > 0.0):
        raise ValueError(f"cfg and shift must be finite > 0, got cfg={cfg!r}, shift={shift!r}.")
    if isinstance(seed, bool):
        raise ValueError("seed must be an int, not bool.")

    w_i, h_i = _validate_dimensions_mult16(width, height, "Qwen-Image-Edit-2511")

    safe_loras = _parse_extra_loras(
        lora_name=lora_name,
        lora_strength=lora_strength,
        angles_lora_name=angles_lora_name,
        angles_lora_strength=angles_lora_strength,
        anime_lora_name=anime_lora_name,
        anime_lora_strength=anime_lora_strength,
        extra_loras=extra_loras,
    )

    if ref_image1_filename is not None:
        ref1 = _require_non_empty_str(ref_image1_filename, "ref_image1_filename")
    elif master_spec is not None:
        ref1 = _ref_filename(master_spec.char_master_path)
    else:
        raise ValueError("ref_image1_filename (CHAR_master) is required.")

    if ref_image2_filename is not None:
        ref2 = _require_non_empty_str(ref_image2_filename, "ref_image2_filename")
    elif master_spec is not None:
        ref2 = _ref_filename(master_spec.env_master_path)
    else:
        raise ValueError("ref_image2_filename (ENV_master) is required.")

    if ref_image3_filename is not None:
        ref3 = _normalize_optional_str(ref_image3_filename, "ref_image3_filename")
    elif master_spec is not None and master_spec.prop_ref_path is not None:
        ref3 = _ref_filename(master_spec.prop_ref_path)
    else:
        ref3 = None

    raw_prompt = _require_non_empty_str(edit_prompt, "edit_prompt")
    pos_prompt = master_spec.compose_shot_prompt(raw_prompt) if master_spec is not None else raw_prompt
    if negative_prompt is not None:
        neg_prompt = str(negative_prompt)
    elif master_spec is not None:
        neg_prompt = master_spec.negative_anchor
    else:
        neg_prompt = _DEFAULT_NEGATIVE_PROMPT

    wf: dict[str, dict[str, Any]] = {
        "1": _loader_node_for_unet(unet_name),
    }
    model_ref: list[Any] = ["1", 0]
    for idx, (safe_lora, safe_strength) in enumerate(safe_loras):
        nid = "2" if idx == 0 else f"2_{idx + 1}"
        wf[nid] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": safe_lora,
                "strength_model": safe_strength,
            },
        }
        model_ref = [nid, 0]

    wf["3"] = {
        "class_type": "ModelSamplingAuraFlow",
        "inputs": {"model": model_ref, "shift": shift_f},
    }
    wf["4"] = {
        "class_type": "CFGNorm",
        "inputs": {"model": ["3", 0], "strength": 1.0},
    }
    wf["5"] = {
        "class_type": "CLIPLoader",
        "inputs": {
            "clip_name": _require_non_empty_str(clip_name, "clip_name"),
            "type": "qwen_image",
            "device": "default",
        },
    }
    wf["6"] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": _require_non_empty_str(vae_name, "vae_name")},
    }
    wf["7"] = {"class_type": "LoadImage", "inputs": {"image": ref1}}
    wf["7b"] = {"class_type": "LoadImage", "inputs": {"image": ref2}}

    pos_inputs: dict[str, Any] = {
        "clip": ["5", 0],
        "prompt": pos_prompt,
        "vae": ["6", 0],
        "image1": ["7", 0],
        "image2": ["7b", 0],
    }
    neg_inputs: dict[str, Any] = {
        "clip": ["5", 0],
        "prompt": neg_prompt,
        "vae": ["6", 0],
        "image1": ["7", 0],
        "image2": ["7b", 0],
    }
    if ref3 is not None:
        wf["7c"] = {"class_type": "LoadImage", "inputs": {"image": ref3}}
        pos_inputs["image3"] = ["7c", 0]
        neg_inputs["image3"] = ["7c", 0]

    wf["8"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos_inputs}
    wf["9"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": neg_inputs}
    wf["10"] = {
        "class_type": "EmptySD3LatentImage",
        "inputs": {"width": w_i, "height": h_i, "batch_size": 1},
    }
    wf["11"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["4", 0],
            "positive": ["8", 0],
            "negative": ["9", 0],
            "latent_image": ["10", 0],
            "seed": int(seed),
            "steps": steps_i,
            "cfg": cfg_f,
            "sampler_name": _require_non_empty_str(sampler_name, "sampler_name"),
            "scheduler": _require_non_empty_str(scheduler, "scheduler"),
            "denoise": 1.0,
        },
    }
    wf["12"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["11", 0], "vae": ["6", 0]},
    }
    wf["13"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": ["12", 0],
            "filename_prefix": _require_non_empty_str(filename_prefix, "filename_prefix"),
        },
    }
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
    """Build `NetaYumev4` + `gemma_2_2b_fp16` + `FLUX_Anime_VAE_B2` img2img harmonizer workflow.

    Applies a gentle unifying img2img pass (`denoise=0.24` default, `(0.0, 0.5]`, `steps=24..28`)
    across keyframes to align line weight, cel shading, and eye rendering.
    """
    in_name = _require_non_empty_str(input_image_filename, "input_image_filename")
    pos_str = _require_non_empty_str(positive_prompt, "positive_prompt")
    if system_prompt not in ("superior", "alignment"):
        raise ValueError(
            f"CLIPTextEncodeLumina2 system_prompt must be 'superior' or 'alignment', got {system_prompt!r}."
        )
    if isinstance(steps, bool):
        raise ValueError(f"steps must be an int in [24, 28], got {steps!r}.")
    steps_i = int(steps)
    if not (24 <= steps_i <= 28):
        raise ValueError(f"Style harmonizer steps must be in [24, 28], got {steps_i}.")
    if isinstance(denoise, bool) or isinstance(cfg, bool) or isinstance(shift, bool):
        raise ValueError("denoise, cfg, and shift must be numeric, not bool.")
    denoise_f = float(denoise)
    if not (math.isfinite(denoise_f) and 0.0 < denoise_f <= 0.5):
        raise ValueError(f"Style harmonizer denoise must be finite in (0.0, 0.5], got {denoise!r}.")
    cfg_f = float(cfg)
    shift_f = float(shift)
    if not (math.isfinite(cfg_f) and cfg_f > 0.0 and math.isfinite(shift_f) and shift_f > 0.0):
        raise ValueError(f"cfg and shift must be finite > 0, got cfg={cfg!r}, shift={shift!r}.")
    if isinstance(seed, bool):
        raise ValueError("seed must be an int, not bool.")

    wf: dict[str, dict[str, Any]] = {
        "1": _loader_node_for_unet(unet_name),
        "2": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": shift_f},
        },
        "3": {
            "class_type": "RenormCFG",
            "inputs": {"model": ["2", 0], "cfg_trunc": 100.0, "renorm_cfg": 1.0},
        },
        "4": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": _require_non_empty_str(clip_name, "clip_name"),
                "type": "lumina2",
                "device": "default",
            },
        },
        "5": {
            "class_type": "CLIPTextEncodeLumina2",
            "inputs": {"system_prompt": system_prompt, "user_prompt": pos_str, "clip": ["4", 0]},
        },
        "6": {
            "class_type": "CLIPTextEncodeLumina2",
            "inputs": {
                "system_prompt": system_prompt,
                "user_prompt": str(negative_prompt),
                "clip": ["4", 0],
            },
        },
        "7": {
            "class_type": "LoadImage",
            "inputs": {"image": in_name},
        },
        "8": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": _require_non_empty_str(vae_name, "vae_name")},
        },
        "9": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["7", 0], "vae": ["8", 0]},
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": ["9", 0],
                "seed": int(seed),
                "steps": steps_i,
                "cfg": cfg_f,
                "sampler_name": _require_non_empty_str(sampler_name, "sampler_name"),
                "scheduler": _require_non_empty_str(scheduler, "scheduler"),
                "denoise": denoise_f,
            },
        },
        "11": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["10", 0], "vae": ["8", 0]},
        },
        "12": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["11", 0],
                "filename_prefix": _require_non_empty_str(filename_prefix, "filename_prefix"),
            },
        },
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
    graphs: list[dict[str, dict[str, Any]]] = []
    for idx, fname in enumerate(items):
        wf = build_style_harmonizer_img2img_workflow(
            input_image_filename=fname,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            steps=steps,
            cfg=cfg,
            shift=shift,
            denoise=denoise,
            sampler_name=sampler_name,
            scheduler=scheduler,
            system_prompt=system_prompt,
            unet_name=unet_name,
            clip_name=clip_name,
            vae_name=vae_name,
            filename_prefix=f"{root}/shot_{idx + 1:02d}",
        )
        graphs.append(wf)
    return graphs


def _normalize_prompt_key(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def validate_distinct_shot_motion_prompts(
    shot_prompts: Sequence[str],
    *,
    prompt_cache_keys: Sequence[str] | None = None,
    shot_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate that shots do not reuse identical motion prompts or prompt-cache `.pt` keys."""
    prompts = list(shot_prompts or ())
    n = len(prompts)

    if shot_ids is not None:
        ids = [str(s).strip() for s in shot_ids]
        if len(ids) != n:
            raise ValueError(f"shot_ids length ({len(ids)}) must match shot_prompts length ({n}).")
        for idx, sid in enumerate(ids):
            if not sid:
                ids[idx] = f"shot_{idx:02d}"
    else:
        ids = [f"shot_{idx:02d}" for idx in range(n)]

    norm_prompts = [_normalize_prompt_key(p) for p in prompts]
    empty_prompt_shots = [ids[i] for i, norm in enumerate(norm_prompts) if not norm]

    duplicate_prompt_pairs: list[tuple[str, str]] = []
    for i in range(n):
        if not norm_prompts[i]:
            continue
        for j in range(i + 1, n):
            if norm_prompts[i] == norm_prompts[j]:
                duplicate_prompt_pairs.append((ids[i], ids[j]))

    duplicate_cache_key_pairs: list[tuple[str, str]] = []
    unique_cache_key_count: int | None = None
    if prompt_cache_keys is not None:
        keys = [str(k or "").strip().lower() for k in prompt_cache_keys]
        if len(keys) != n:
            raise ValueError(
                f"prompt_cache_keys length ({len(keys)}) must match shot_prompts length ({n})."
            )
        non_empty_keys = [k for k in keys if k]
        unique_cache_key_count = len(set(non_empty_keys))
        for i in range(n):
            if not keys[i]:
                continue
            for j in range(i + 1, n):
                if keys[i] == keys[j]:
                    duplicate_cache_key_pairs.append((ids[i], ids[j]))

    defects: list[str] = []
    if duplicate_prompt_pairs or duplicate_cache_key_pairs:
        defects.append(REUSED_PROMPT_DEFECT)

    result = {
        "passed": len(defects) == 0,
        "defects": defects,
        "duplicate_prompt_pairs": duplicate_prompt_pairs,
        "duplicate_cache_key_pairs": duplicate_cache_key_pairs,
        "shot_count": n,
        "unique_prompt_count": len({p for p in norm_prompts if p}),
        "unique_cache_key_count": unique_cache_key_count,
        "empty_prompt_shots": empty_prompt_shots,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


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
