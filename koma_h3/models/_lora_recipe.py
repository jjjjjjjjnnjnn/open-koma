"""Style-LoRA training recipe compiler and TOML/YAML config renderers (pure stdlib, Apache-2.0)."""

from __future__ import annotations

import json
import math
from typing import Any

from ._lora_specs import (
    FAMILY_SPECS,
    SUPPORTED_FAMILIES,
    SUPPORTED_TRAINERS,
    _validate_trigger_token,
)


def _select_vram_tier(vram_tier_gb: float) -> str:
    if vram_tier_gb <= 0:
        raise ValueError(f"vram_tier_gb must be positive; got {vram_tier_gb}")
    if vram_tier_gb <= 12.0:
        return "8gb"
    if vram_tier_gb < 20.0:
        return "16gb"
    return "24gb"


def _render_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    scalar_items = [(k, v) for k, v in data.items() if not isinstance(v, dict)]
    dict_items = [(k, v) for k, v in data.items() if isinstance(v, dict)]
    for key, val in scalar_items:
        lines.append(f"{key} = {_toml_value(val)}")
    for section, table in dict_items:
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for key, val in table.items():
            lines.append(f"{key} = {_toml_value(val)}")
    return "\n".join(lines) + "\n"


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False, allow_nan=False)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in val) + "]"
    return json.dumps(str(val), ensure_ascii=False, allow_nan=False)


def _render_yaml(data: dict[str, Any], indent: int = 0) -> str:
    pad = " " * indent
    lines: list[str] = []
    for key, val in data.items():
        if isinstance(val, dict):
            lines.append(f"{pad}{key}:")
            lines.append(_render_yaml(val, indent + 2).rstrip("\n"))
        elif isinstance(val, (list, tuple)):
            lines.append(f"{pad}{key}:")
            for item in val:
                if isinstance(item, dict):
                    first = True
                    for ik, iv in item.items():
                        prefix = f"{pad}  - " if first else f"{pad}    "
                        lines.append(f"{prefix}{ik}: {_yaml_scalar(iv)}")
                        first = False
                else:
                    lines.append(f"{pad}  - {_yaml_scalar(item)}")
        else:
            lines.append(f"{pad}{key}: {_yaml_scalar(val)}")
    return "\n".join(lines) + "\n"


def _yaml_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    return json.dumps(str(val), ensure_ascii=False, allow_nan=False)


def compile_lora_training_recipe(
    target_family: str,
    vram_tier_gb: float,
    trigger_token: str,
    dataset_summary: dict[str, Any],
    trainer: str = "musubi_tuner",
) -> dict[str, Any]:
    """Compile a trainer config for style LoRA fine-tuning (zero ``torch``).

    Supports ``minimax_h3``, ``wan22_apache``, and ``z_image_turbo`` across
    8 GB (``rank=16``, fp8, ``blocks_to_swap``, ``gradient_checkpointing=True``),
    16 GB, and 24 GB+ (``rank=32``, ``bf16``) VRAM tiers for ``musubi_tuner``,
    ``ai_toolkit``, and ``kohya_ss``.
    """
    fam_key = str(target_family).strip().lower()
    if fam_key not in FAMILY_SPECS:
        raise ValueError(
            f"Unsupported target_family '{target_family}'; expected one of {SUPPORTED_FAMILIES}"
        )
    tr_key = str(trainer).strip().lower()
    if tr_key not in SUPPORTED_TRAINERS:
        raise ValueError(
            f"Unsupported trainer '{trainer}'; expected one of {SUPPORTED_TRAINERS}"
        )
    if not isinstance(dataset_summary, dict):
        raise TypeError("dataset_summary must be a dict")

    tok_ok, tok_errors = _validate_trigger_token(trigger_token)
    if not tok_ok:
        raise ValueError("Invalid trigger_token: " + "; ".join(tok_errors))
    clean_tok = trigger_token.strip()

    tier = _select_vram_tier(float(vram_tier_gb))
    spec = FAMILY_SPECS[fam_key]
    image_count = max(1, int(dataset_summary.get("image_count") or 12))
    dataset_ready = bool(dataset_summary.get("pass", False))
    audit_errors = list(dataset_summary.get("errors") or [])
    audit_warnings = list(dataset_summary.get("warnings") or [])
    if tr_key not in spec["recommended_trainers"]:
        audit_warnings.append(
            f"trainer '{tr_key}' is supported via generic template; recommended for "
            f"{fam_key}: {list(spec['recommended_trainers'])}"
        )

    if tier == "8gb":
        rank, alpha = 16, 16
        precision, mixed_precision = "fp8", "bf16"
        grad_ckpt = True
        blocks_to_swap = int(spec["blocks_to_swap_8gb"])
        batch_size, grad_accum = 1, 4
        width, height = spec["res_8gb"]
        target_frames = int(spec["frames_8gb"])
        optimizer, lr = "adamw8bit", 1e-4
    elif tier == "16gb":
        rank, alpha = 24, 24
        precision, mixed_precision = "bf16", "bf16"
        grad_ckpt = True
        blocks_to_swap = int(spec["blocks_to_swap_16gb"])
        batch_size, grad_accum = 1, 2
        width, height = spec["res_16gb"]
        target_frames = int(spec["frames_16gb"])
        optimizer, lr = "adamw8bit", 1e-4
    else:
        rank, alpha = 32, 32
        precision, mixed_precision = "bf16", "bf16"
        grad_ckpt = False
        blocks_to_swap = int(spec["blocks_to_swap_24gb"])
        batch_size = 2 if spec["modality"] == "image" else 1
        grad_accum = 2
        width, height = spec["res_24gb"]
        target_frames = int(spec["frames_24gb"])
        optimizer, lr = "adamw8bit", 1.2e-4

    # Aim ~1,200 optimizer steps total across the curated style plates.
    effective_batch = max(1, batch_size * grad_accum)
    steps_per_epoch = max(1, math.ceil(image_count / effective_batch))
    epochs = max(6, min(40, math.ceil(1200 / (steps_per_epoch * 4))))

    rel_dataset_dir = f"./datasets/{clean_tok}"
    rel_output_dir = f"./outputs/{clean_tok}_{fam_key}_{tier}"
    output_name = f"{clean_tok}_{fam_key}_r{rank}"

    hyperparams = {
        "rank": rank,
        "network_alpha": alpha,
        "precision": precision,
        "mixed_precision": mixed_precision,
        "gradient_checkpointing": grad_ckpt,
        "blocks_to_swap": blocks_to_swap,
        "optimizer": optimizer,
        "learning_rate": lr,
        "lr_scheduler": "cosine_with_restarts",
        "lr_warmup_ratio": 0.05,
        "train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "max_train_epochs": epochs,
        "resolution": [width, height],
        "target_frames": target_frames,
        "bucket_step": spec["bucket_step"],
        "cache_latents_to_disk": True,
        "cache_text_encoder_outputs_to_disk": True,
        "target_modules": list(spec["target_modules"]),
        "save_every_n_epochs": max(2, epochs // 4),
    }

    if tr_key == "musubi_tuner":
        config_format = "toml"
        trainer_config: dict[str, Any] = {
            "general": {
                "target_family": fam_key,
                "output_dir": rel_output_dir,
                "output_name": output_name,
                "mixed_precision": mixed_precision,
                "fp8_base": precision == "fp8",
                "gradient_checkpointing": grad_ckpt,
                "blocks_to_swap": blocks_to_swap,
                "cache_latents_to_disk": True,
                "cache_text_encoder_outputs_to_disk": True,
                "save_precision": "bf16",
                "save_every_n_epochs": hyperparams["save_every_n_epochs"],
            },
            "network": {
                "network_module": "networks.lora",
                "network_dim": rank,
                "network_alpha": alpha,
                "target_modules": list(spec["target_modules"]),
            },
            "optimizer": {
                "optimizer_type": optimizer,
                "learning_rate": lr,
                "lr_scheduler": "cosine_with_restarts",
                "lr_warmup_ratio": 0.05,
                "max_train_epochs": epochs,
            },
            "dataset": {
                "dataset_dir": rel_dataset_dir,
                "caption_extension": ".txt",
                "trigger_token": clean_tok,
                "resolution": [width, height],
                "target_frames": target_frames,
                "frame_rule": spec["frame_rule"],
                "batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "enable_bucket": True,
                "bucket_reso_steps": spec["bucket_step"],
            },
        }
        rendered_config = _render_toml(trainer_config)
    elif tr_key == "ai_toolkit":
        config_format = "yaml"
        trainer_config = {
            "job": "extension",
            "config": {
                "name": output_name,
                "output_folder": rel_output_dir,
                "device": "cuda:0",
                "model": {
                    "name_or_path": spec["base_model_hint"],
                    "quantize": precision == "fp8",
                    "dtype": precision,
                    "blocks_to_swap": blocks_to_swap,
                },
                "network": {
                    "type": "lora",
                    "linear": rank,
                    "linear_alpha": alpha,
                    "target_modules": list(spec["target_modules"]),
                },
                "train": {
                    "batch_size": batch_size,
                    "gradient_accumulation_steps": grad_accum,
                    "epochs": epochs,
                    "optimizer": optimizer,
                    "lr": lr,
                    "dtype": mixed_precision,
                    "gradient_checkpointing": grad_ckpt,
                    "cache_latents_to_disk": True,
                    "cache_text_encoder_outputs_to_disk": True,
                },
                "datasets": [
                    {
                        "folder_path": rel_dataset_dir,
                        "caption_ext": "txt",
                        "trigger_word": clean_tok,
                        "resolution": [width, height],
                        "num_frames": target_frames,
                    }
                ],
            },
        }
        rendered_config = _render_yaml(trainer_config)
    else:
        config_format = "toml"
        trainer_config = {
            "model_arguments": {
                "target_family": fam_key,
                "pretrained_model_hint": spec["base_model_hint"],
                "mixed_precision": mixed_precision,
                "fp8_base": precision == "fp8",
            },
            "network_arguments": {
                "network_module": "networks.lora",
                "network_dim": rank,
                "network_alpha": alpha,
                "target_modules": list(spec["target_modules"]),
            },
            "training_arguments": {
                "output_dir": rel_output_dir,
                "output_name": output_name,
                "train_batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "max_train_epochs": epochs,
                "optimizer_type": optimizer,
                "learning_rate": lr,
                "gradient_checkpointing": grad_ckpt,
                "blocks_to_swap": blocks_to_swap,
                "cache_latents_to_disk": True,
                "cache_text_encoder_outputs_to_disk": True,
                "save_model_as": "safetensors",
            },
            "dataset_arguments": {
                "train_data_dir": rel_dataset_dir,
                "caption_extension": ".txt",
                "trigger_token": clean_tok,
                "resolution": f"{width},{height}",
                "enable_bucket": True,
                "bucket_reso_steps": spec["bucket_step"],
            },
        }
        rendered_config = _render_toml(trainer_config)

    return {
        "schema_version": "1.0",
        "target_family": fam_key,
        "family_display_name": spec["display_name"],
        "weight_license": spec["weight_license"],
        "is_apache_only": spec["is_apache_only"],
        "trainer": tr_key,
        "vram_tier": tier,
        "vram_tier_gb": float(vram_tier_gb),
        "trigger_token": clean_tok,
        "dataset_ready": dataset_ready,
        "dataset_image_count": image_count,
        "audit_errors": audit_errors,
        "audit_warnings": audit_warnings,
        "paths": {
            "dataset_dir": rel_dataset_dir,
            "output_dir": rel_output_dir,
            "output_name": output_name,
        },
        "hyperparams": hyperparams,
        "config_format": config_format,
        "trainer_config": trainer_config,
        "rendered_config": rendered_config,
    }
