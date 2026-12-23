"""Model family specs, constants, and trigger-token validation for style LoRA recipes (Apache-2.0)."""

from __future__ import annotations

import re
from typing import Any

SUPPORTED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
SUPPORTED_CAPTION_EXTS = (".txt", ".caption")
SKIP_DIRS = frozenset({"__pycache__", ".git", ".ipynb_checkpoints"})

SUPPORTED_FAMILIES = ("minimax_h3", "wan22_apache", "z_image_turbo")
SUPPORTED_TRAINERS = ("musubi_tuner", "ai_toolkit", "kohya_ss")

GENERIC_TRIGGER_TOKENS = frozenset({
    "style",
    "anime",
    "image",
    "video",
    "lora",
    "art",
    "cel",
    "test",
    "demo",
    "default",
    "model",
})

FORBIDDEN_AI_PLASTIC_TERMS: tuple[str, ...] = (
    "3d glossy",
    "plastic skin",
    "glossy plastic",
    "unreal engine",
    "octane render",
    "photorealistic cgi",
    "over-rendered",
    "ai plastic",
    "rainbow latent soup",
    "pure white blowout",
    "neon cyberpunk glow",
    "floating hologram",
    "stock sunrise",
    "black bars",
    "dark vignette",
    "muddy shadows",
)

TRIGGER_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{2,47}$")
LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]{1,2}[^\s,;\"']+|file:///[A-Za-z0-9_.:/-]+|(?:/[Uu]sers|/home)/[A-Za-z0-9_.-]+)"
)
CN_PHONE_RE = re.compile(r"\b(?:1[3-9]\d{9})\b")

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "minimax_h3": {
        "display_name": "MiniMax-H3 (Ref2VA / FL2VA)",
        "weight_license": "MiniMax-H3 Community License",
        "is_apache_only": False,
        "modality": "video",
        "base_model_hint": "MiniMaxAI/MiniMax-H3",
        "frame_rule": "17k+5 (use 1-frame still buckets for pure style images)",
        "target_modules": ("qkv_proj", "out_proj", "fc1", "fc2"),
        "bucket_step": 32,
        "res_8gb": (768, 448),
        "res_16gb": (960, 544),
        "res_24gb": (1280, 720),
        "frames_8gb": 49,
        "frames_16gb": 65,
        "frames_24gb": 81,
        "blocks_to_swap_8gb": 16,
        "blocks_to_swap_16gb": 8,
        "blocks_to_swap_24gb": 0,
        "recommended_trainers": ("musubi_tuner", "ai_toolkit"),
    },
    "wan22_apache": {
        "display_name": "Wan 2.2 (Apache-2.0 TI2V-5B / I2V)",
        "weight_license": "Apache-2.0",
        "is_apache_only": True,
        "modality": "video",
        "base_model_hint": "Wan-AI/Wan2.2-TI2V-5B",
        "frame_rule": "4n+1",
        "target_modules": ("q", "k", "v", "o", "ffn.0", "ffn.2"),
        "bucket_step": 16,
        "res_8gb": (832, 480),
        "res_16gb": (1024, 576),
        "res_24gb": (1280, 704),
        "frames_8gb": 49,
        "frames_16gb": 65,
        "frames_24gb": 81,
        "blocks_to_swap_8gb": 16,
        "blocks_to_swap_16gb": 6,
        "blocks_to_swap_24gb": 0,
        "recommended_trainers": ("musubi_tuner", "ai_toolkit", "kohya_ss"),
    },
    "z_image_turbo": {
        "display_name": "Z-Image-Turbo (Apache-2.0 Still Keyframe DiT)",
        "weight_license": "Apache-2.0",
        "is_apache_only": True,
        "modality": "image",
        "base_model_hint": "Tongyi-MAI/Z-Image-Turbo",
        "frame_rule": "still_image (1 frame)",
        "target_modules": ("to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"),
        "bucket_step": 16,
        "res_8gb": (1024, 1024),
        "res_16gb": (1024, 1024),
        "res_24gb": (1024, 1024),
        "frames_8gb": 1,
        "frames_16gb": 1,
        "frames_24gb": 1,
        "blocks_to_swap_8gb": 8,
        "blocks_to_swap_16gb": 0,
        "blocks_to_swap_24gb": 0,
        "recommended_trainers": ("ai_toolkit", "kohya_ss", "musubi_tuner"),
    },
}


def _validate_trigger_token(trigger_token: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not isinstance(trigger_token, str):
        return False, ["trigger_token must be a string"]
    tok = trigger_token.strip()
    if not tok:
        return False, ["trigger_token is empty"]
    if LOCAL_PATH_RE.search(tok):
        errors.append("trigger_token contains a local filesystem path")
    if CN_PHONE_RE.search(tok):
        errors.append("trigger_token matches phone-number PII pattern")
    if not TRIGGER_TOKEN_RE.match(tok):
        errors.append(
            "trigger_token must be 3-48 ASCII chars matching ^[A-Za-z][A-Za-z0-9_]{2,47}$"
        )
    if tok.lower() in GENERIC_TRIGGER_TOKENS:
        errors.append(f"trigger_token '{tok}' is too generic; pick a unique token")
    tok_space = tok.lower().replace("_", " ")
    for term in FORBIDDEN_AI_PLASTIC_TERMS:
        if term in tok_space:
            errors.append(f"trigger_token contains forbidden AI-plastic term '{term}'")
    return (len(errors) == 0), errors
