# SPDX-License-Identifier: Apache-2.0
"""Unified Phase 3 runtime profiles (`colab-l4` / `local-8gb`) with license & region gating."""

from __future__ import annotations

import json
from typing import Any

from koma_h3.v3.ir.capabilities import normalize_region, resolve_allowed_backends

__all__ = ["RUNTIME_PROFILES", "resolve_runtime_profile"]

# Declarative hardware + ComfyUI launch contract per supported runtime profile.
RUNTIME_PROFILES: dict[str, dict[str, Any]] = {
    "colab-l4": {
        "profile": "colab-l4",
        "label": "Colab NVIDIA L4 22 GB",
        "vram_gb": 22,
        "gpu_arch": "sm_89",
        "comfyui_args": ("--reserve-vram", "1.5", "--fast", "fp16_accumulation"),
        "forbidden_flags": ("--highvram", "--normalvram"),
        "real_cugan_tile": 1024,
        "real_cugan_passes": 1,
        "default_h3_quant": "w6a8",
        "voxcpm2_sample_rate": 48000,
        "target_canvas": [3840, 2160],
        "preferred_role": "primary_rd_and_hero",
    },
    "local-8gb": {
        "profile": "local-8gb",
        "label": "Local RTX 5060 8 GB (Blackwell sm_120)",
        "vram_gb": 8,
        "gpu_arch": "sm_120",
        "comfyui_args": ("--reserve-vram", "1.0"),
        "forbidden_flags": ("--highvram", "--normalvram"),
        "real_cugan_tile": 512,
        "real_cugan_passes": 1,
        "default_h3_quant": "Q4_K",
        "voxcpm2_sample_rate": 48000,
        "target_canvas": [3840, 2160],
        "preferred_role": "offline_tests_and_coprocessor",
    },
    "sm120_8gb_safe": {
        "profile": "sm120_8gb_safe",
        "label": "Local RTX 5060 8 GB Safe (Blackwell sm_120, DynamicSwap Exact)",
        "vram_gb": 8,
        "gpu_arch": "sm_120",
        "comfyui_args": ("--reserve-vram", "2", "--disable-pinned-memory"),
        "forbidden_flags": ("--highvram", "--normalvram"),
        "swap_mode": "DynamicSwap Exact",
        "liteca_dtype": "bf16",
        "int8_video_vae": True,
        "exclusive_gpu_lock": True,
        "llm_vram_yield": True,
        "real_cugan_tile": 512,
        "real_cugan_passes": 1,
        "default_h3_quant": "Q4_K",
        "voxcpm2_sample_rate": 48000,
        "target_canvas": [3840, 2160],
        "preferred_role": "sm120_safe_local_hero",
    },
    "l4_22gb_hero": {
        "profile": "l4_22gb_hero",
        "label": "Colab NVIDIA L4 22 GB Hero (sm_89)",
        "vram_gb": 22,
        "gpu_arch": "sm_89",
        "comfyui_args": ("--reserve-vram", "1.5", "--fast", "fp16_accumulation"),
        "forbidden_flags": ("--highvram", "--normalvram"),
        "swap_mode": "DynamicSwap Exact",
        "liteca_dtype": "bf16",
        "int8_video_vae": False,
        "exclusive_gpu_lock": True,
        "llm_vram_yield": False,
        "real_cugan_tile": 1024,
        "real_cugan_passes": 1,
        "default_h3_quant": "w6a8",
        "voxcpm2_sample_rate": 48000,
        "target_canvas": [3840, 2160],
        "preferred_role": "l4_22gb_hero_render",
    },
}


def resolve_runtime_profile(
    profile: str = "local-8gb",
    *,
    apache_only: bool = False,
    region: str = "",
) -> dict[str, Any]:
    """Resolve a runtime profile into a strict RFC-8259 JSON hardware + license budget."""
    if not isinstance(profile, str) or profile not in RUNTIME_PROFILES:
        raise ValueError(f"Unknown runtime profile {profile!r}; expected one of {tuple(RUNTIME_PROFILES)}")
    if not isinstance(apache_only, bool):
        raise ValueError(f"apache_only must be a bool, got {apache_only!r}")
    if not isinstance(region, str):
        raise ValueError(f"region must be a string, got {region!r}")
    base = RUNTIME_PROFILES[profile]
    norm_region = normalize_region(region)
    allowed = resolve_allowed_backends(apache_only=apache_only, region=norm_region)
    h3_backends = [bid for bid in allowed if bid.startswith("minimax_h3_")]
    h3_permitted = bool(h3_backends)
    # Fail-closed effective policy: any mode that excludes H3 behaves as apache_only.
    license_policy = "regional_community_opt_in" if h3_permitted else "apache_only"
    budget = {
        "vram_gb": int(base["vram_gb"]),
        "gpu_arch": str(base["gpu_arch"]),
        "real_cugan_tile": int(base["real_cugan_tile"]),
        "real_cugan_passes": int(base["real_cugan_passes"]),
        "default_h3_quant": str(base["default_h3_quant"]),
        "voxcpm2_sample_rate": int(base["voxcpm2_sample_rate"]),
        "target_canvas": [int(v) for v in base["target_canvas"]],
        "preferred_role": str(base["preferred_role"]),
    }
    args = [str(a) for a in base["comfyui_args"]]
    forbidden = [str(f) for f in base["forbidden_flags"]]
    safe_prompt = (
        f"Runtime profile {profile} ({base['preferred_role']}): launch ComfyUI with "
        f"{' '.join(args)}; never pass {' or '.join(forbidden)}; "
        f"Real-CUGAN tile={base['real_cugan_tile']} passes={base['real_cugan_passes']}; "
        f"H3 quant={base['default_h3_quant']}; VoxCPM2 {base['voxcpm2_sample_rate']} Hz; "
        f"target {base['target_canvas'][0]}x{base['target_canvas'][1]}."
    )
    if not h3_permitted:
        safe_prompt += " License/region gate active: minimax_h3_* backends are forbidden."
    resolved: dict[str, Any] = {
        "schema_version": "1.0",
        "profile": profile,
        "label": str(base["label"]),
        "vram_gb": int(base["vram_gb"]),
        "gpu_arch": str(base["gpu_arch"]),
        "comfyui_args": args,
        "forbidden_flags": forbidden,
        "real_cugan_tile": int(base["real_cugan_tile"]),
        "real_cugan_passes": int(base["real_cugan_passes"]),
        "default_h3_quant": str(base["default_h3_quant"]),
        "voxcpm2_sample_rate": int(base["voxcpm2_sample_rate"]),
        "target_canvas": [int(v) for v in base["target_canvas"]],
        "preferred_role": str(base["preferred_role"]),
        "requested_apache_only": bool(apache_only),
        "region": norm_region,
        "license_policy": license_policy,
        "requested_license_policy": "apache_only" if apache_only else "regional_community_opt_in",
        "allowed_backends": list(allowed),
        "h3_backends": h3_backends,
        "h3_permitted": h3_permitted,
        "hardware_budget": budget,
        "safe_prompt": safe_prompt,
    }
    for opt_key in ("swap_mode", "liteca_dtype", "int8_video_vae", "exclusive_gpu_lock", "llm_vram_yield"):
        if opt_key in base:
            resolved[opt_key] = base[opt_key]
    # Guarantee strict RFC-8259 JSON (no NaN/Infinity, no non-serializable values).
    json.dumps(resolved, ensure_ascii=False, allow_nan=False)
    return resolved
