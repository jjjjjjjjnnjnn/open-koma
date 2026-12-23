"""Dual-master consistency specs, LoRA blocklist guards & prompt deduplication (Apache-2.0)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from typing import Any

DEFAULT_QWEN_EDIT_UNET = "qwen-image-edit-2511-Q3_K_S.gguf"
DEFAULT_QWEN_EDIT_CLIP = "qwen_2.5_vl_7b_nvfp4.safetensors"
DEFAULT_QWEN_EDIT_VAE = "qwen_image_vae.safetensors"
DEFAULT_NETAYUME_UNET = "NetaYumev4_unet-Q8_0.gguf"
DEFAULT_NETAYUME_CLIP = "gemma_2_2b_fp16.safetensors"
DEFAULT_HARMONIZER_VAE = "FLUX_Anime_VAE_B2.safetensors"

_FORBIDDEN_DUAL_REF_LORA_SUBSTRINGS: tuple[str, ...] = (
    "lightning-4steps", "lightning_4steps", "lightning4steps", "lightning",
    "4steps", "4-step", "4_step", "anime-2000", "anime_2000", "anime2000",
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
    return {"class_type": "UNETLoader", "inputs": {"unet_name": name, "weight_dtype": str(weight_dtype)}}


def _assert_dual_ref_lora_allowed(lora_name: str) -> str:
    name = _require_non_empty_str(lora_name, "lora_name")
    low = name.lower()
    for token in _FORBIDDEN_DUAL_REF_LORA_SUBSTRINGS:
        if token in low:
            raise ValueError(
                f"Forbidden LoRA {name!r} matched {token!r}: dual-ref Qwen-Image-Edit-2511 "
                "workflows strictly forbid distilled 4-step and Anime-2000 LoRAs."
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
                _push(str(entry.get("lora_name", entry.get("name", ""))), entry.get("strength_model", entry.get("strength", 0.75)))
            elif isinstance(entry, (tuple, list)) and len(entry) == 2:
                _push(str(entry[0]), entry[1])
            else:
                raise ValueError(f"extra_loras[{idx}] must be str, (name, strength), or mapping, got {entry!r}.")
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
        for fn in ("char_master_path", "char_prompt_anchor", "env_master_path", "env_prompt_anchor", "lighting_palette_signature", "char_id", "env_id"):
            object.__setattr__(self, fn, _require_non_empty_str(getattr(self, fn), fn))
        object.__setattr__(self, "prop_ref_path", _normalize_optional_str(self.prop_ref_path, "prop_ref_path"))
        object.__setattr__(self, "prop_prompt_anchor", _normalize_optional_str(self.prop_prompt_anchor, "prop_prompt_anchor"))
        object.__setattr__(self, "negative_anchor", str(self.negative_anchor or "").strip())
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
        if str(camera_note or "").strip():
            parts.append(f"Framing: {str(camera_note).strip()}.")
        parts.append(f"Shot action: {action}.")
        parts.append("No subtitles, no captions, no speech bubbles, no text overlays, no watermark.")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "char_master_path": self.char_master_path, "char_prompt_anchor": self.char_prompt_anchor,
            "env_master_path": self.env_master_path, "env_prompt_anchor": self.env_prompt_anchor,
            "lighting_palette_signature": self.lighting_palette_signature,
            "prop_ref_path": self.prop_ref_path, "prop_prompt_anchor": self.prop_prompt_anchor,
            "negative_anchor": self.negative_anchor, "char_id": self.char_id, "env_id": self.env_id,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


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
        ids = [str(s).strip() or f"shot_{idx:02d}" for idx, s in enumerate(shot_ids)]
        if len(ids) != n:
            raise ValueError(f"shot_ids length ({len(ids)}) must match shot_prompts length ({n}).")
    else:
        ids = [f"shot_{idx:02d}" for idx in range(n)]
    norm_prompts = [" ".join(str(p or "").strip().lower().split()) for p in prompts]
    empty_shots = [ids[i] for i, norm in enumerate(norm_prompts) if not norm]
    dup_prompts = [(ids[i], ids[j]) for i in range(n) if norm_prompts[i] for j in range(i + 1, n) if norm_prompts[i] == norm_prompts[j]]
    dup_keys: list[tuple[str, str]] = []
    uniq_key_count: int | None = None
    if prompt_cache_keys is not None:
        keys = [str(k or "").strip().lower() for k in prompt_cache_keys]
        if len(keys) != n:
            raise ValueError(f"prompt_cache_keys length ({len(keys)}) must match shot_prompts length ({n}).")
        uniq_key_count = len({k for k in keys if k})
        dup_keys = [(ids[i], ids[j]) for i in range(n) if keys[i] for j in range(i + 1, n) if keys[i] == keys[j]]
    defects = [REUSED_PROMPT_DEFECT] if (dup_prompts or dup_keys) else []
    result = {
        "passed": len(defects) == 0, "defects": defects,
        "duplicate_prompt_pairs": dup_prompts, "duplicate_cache_key_pairs": dup_keys,
        "shot_count": n, "unique_prompt_count": len({p for p in norm_prompts if p}),
        "unique_cache_key_count": uniq_key_count, "empty_prompt_shots": empty_shots,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


__all__ = [
    "DEFAULT_HARMONIZER_VAE", "DEFAULT_NETAYUME_CLIP", "DEFAULT_NETAYUME_UNET",
    "DEFAULT_QWEN_EDIT_CLIP", "DEFAULT_QWEN_EDIT_UNET", "DEFAULT_QWEN_EDIT_VAE",
    "DualMasterAssetSpec", "REUSED_PROMPT_DEFECT", "_DEFAULT_NEGATIVE_PROMPT",
    "_loader_node_for_unet", "_normalize_optional_str", "_parse_extra_loras",
    "_require_non_empty_str", "_validate_dimensions_mult16",
    "validate_distinct_shot_motion_prompts",
]
