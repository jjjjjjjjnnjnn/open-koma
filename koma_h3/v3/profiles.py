# SPDX-License-Identifier: Apache-2.0
"""Unified Phase 3 runtime profiles (`colab-l4` / `local-8gb`) with license & region gating."""

from __future__ import annotations

import json
import math
from typing import Any

from koma_h3.v3.ir.capabilities import normalize_region, resolve_allowed_backends

__all__ = [
    "RUNTIME_PROFILES",
    "SM120_8GB_VERIFIED_CONTRACTS",
    "evaluate_local_8gb_preflight",
    "resolve_runtime_profile",
]

# Verified RTX 5060 Laptop 8 GB (Blackwell sm_120) telemetry budgets (pure stdlib).
SM120_8GB_VERIFIED_CONTRACTS: dict[str, Any] = {
    "gpu_label": "RTX 5060 Laptop 8 GB",
    "gpu_arch": "sm_120",
    "vram_total_mib": 8192.0,
    "ring3_sync": {
        "mode": "ring3_sync",
        "speedup_vs_naive": 3.05,
        "speedup_vs_exact": 1.62,
        "peak_wddm_rss_gib": 12.26,
        "full_pin_rss_gib": 19.27,
        "rss_delta_pct": -36.4,
        "ms_per_step": 749.08,
        "bitwise_equal": True,
    },
    "liteca_k3_h3_bf16": {
        "mode": "K3",
        "horizon": "H3",
        "dtype": "bf16",
        "compressed_mib": 541.5,
        "baseline_mib": 8640.0,
        "compression_ratio_x": 15.96,
        "vram_delta_pct": -93.73,
        "forbid_fp32_banks": True,
        "cosine_similarity": 0.99503,
    },
    "int8_convrot_fused": {
        "peak_vram_alloc_mib": 2471.86,
        "ms_per_frame": 82.27,
        "ms_per_tile_median": 116.54,
        "speedup_vs_fp16_dequant": 2.83,
        "peak_vram_delta_pct": -48.4,
        "psnr_db_vs_tensor_peak": 62.02,
    },
    "bg_rife_char_hold": {
        "cadence_rule": "on-2s",
        "output_fps": 48,
        "inner_char_unique_step_ratio": 0.25,
        "forbid_naive_rife_on_cel_characters": True,
    },
    "resident_vram_guard": {
        "max_occupied_vram_mib": 1500.0,
        "example_conflict": "resident LM Studio (~5 GB VRAM)",
    },
}


def _finite_nonneg(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def evaluate_local_8gb_preflight(
    *,
    used_mib: float | None = None,
    max_used_mib: float = 1500.0,
    liteca_dtype: str = "bf16",
    char_interp_mode: str = "bg_rife_char_hold",
    ring3_sync_enabled: bool = True,
    int8_convrot_vae: bool = True,
) -> dict[str, Any]:
    """Offline-safe preflight check against verified RTX 5060 8 GB sm_120 contracts."""
    cap = _finite_nonneg(max_used_mib, "max_used_mib")
    defects: list[str] = []
    warnings: list[str] = []
    used_val: float | None = None
    if used_mib is None:
        vram_status = "unmeasured"
        vram_ok: bool | None = None
        warnings.append("vram_usage_not_measured")
    else:
        used_val = _finite_nonneg(used_mib, "used_mib")
        if used_val > cap:
            vram_status = "occupied_over_budget"
            vram_ok = False
            defects.append("resident_vram_exceeds_budget")
            warnings.append("Unload resident GPU processes (e.g., LM Studio ~5 GB) before local 8 GB run.")
        else:
            vram_status = "clear"
            vram_ok = True

    norm_dtype = str(liteca_dtype or "").strip().lower()
    if norm_dtype == "fp32":
        defects.append("liteca_fp32_bank_forbidden")
    elif norm_dtype != "bf16":
        defects.append("liteca_non_bf16_dtype")

    norm_interp = str(char_interp_mode or "").strip().lower()
    if norm_interp in ("naive_rife", "full_rife", "rife_on_characters"):
        defects.append("naive_rife_on_cel_characters_forbidden")
    elif norm_interp != "bg_rife_char_hold":
        defects.append("char_interp_mode_not_on_2s_hold")

    if not ring3_sync_enabled:
        warnings.append("ring3_sync_disabled_higher_rss_risk")
    if not int8_convrot_vae:
        warnings.append("int8_convrot_vae_disabled_higher_vram_risk")

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "profile": "local-8gb",
        "gpu_arch": "sm_120",
        "passed": not defects,
        "defects": defects,
        "warnings": warnings,
        "used_mib": round(used_val, 2) if used_val is not None else None,
        "max_used_mib": round(cap, 2),
        "vram_guard_status": vram_status,
        "vram_ok": vram_ok,
        "liteca_dtype": norm_dtype,
        "char_interp_mode": norm_interp,
        "ring3_sync_enabled": bool(ring3_sync_enabled),
        "int8_convrot_vae": bool(int8_convrot_vae),
        "contracts": SM120_8GB_VERIFIED_CONTRACTS,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report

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
    if profile in ("local-8gb", "sm120_8gb_safe"):
        resolved["sm120_8gb_contracts"] = SM120_8GB_VERIFIED_CONTRACTS
    # Guarantee strict RFC-8259 JSON (no NaN/Infinity, no non-serializable values).
    json.dumps(resolved, ensure_ascii=False, allow_nan=False)
    return resolved
