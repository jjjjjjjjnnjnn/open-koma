"""Clean-room style LoRA dataset auditor and training recipe compiler facade (Apache-2.0).

Uses only Python stdlib, NumPy, and lazily imported Pillow (zero ``torch`` dependency).
All emitted paths and reports are relative POSIX placeholders with zero local
OS user paths or PII literals.
"""

from __future__ import annotations

from ._lora_dataset_audit import audit_style_dataset
from ._lora_recipe import compile_lora_training_recipe
from ._lora_specs import (
    CN_PHONE_RE,
    FAMILY_SPECS,
    FORBIDDEN_AI_PLASTIC_TERMS,
    GENERIC_TRIGGER_TOKENS,
    LOCAL_PATH_RE,
    SKIP_DIRS,
    SUPPORTED_CAPTION_EXTS,
    SUPPORTED_FAMILIES,
    SUPPORTED_IMAGE_EXTS,
    SUPPORTED_TRAINERS,
    TRIGGER_TOKEN_RE,
)
from ._lora_turnaround_audit import (
    REQUIRED_TURNAROUND_VIEWS,
    audit_turnaround_sheet_set,
)

__all__ = [
    "SUPPORTED_IMAGE_EXTS",
    "SUPPORTED_CAPTION_EXTS",
    "SKIP_DIRS",
    "SUPPORTED_FAMILIES",
    "SUPPORTED_TRAINERS",
    "GENERIC_TRIGGER_TOKENS",
    "FORBIDDEN_AI_PLASTIC_TERMS",
    "TRIGGER_TOKEN_RE",
    "LOCAL_PATH_RE",
    "CN_PHONE_RE",
    "FAMILY_SPECS",
    "REQUIRED_TURNAROUND_VIEWS",
    "audit_style_dataset",
    "compile_lora_training_recipe",
    "audit_turnaround_sheet_set",
]
