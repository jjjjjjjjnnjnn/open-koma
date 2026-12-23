"""Safe attention backend policy for Blackwell sm_120 (pure stdlib).

Defaults to PyTorch SDPA / SageAttention2 `auto` with kernel-free `SEE-Attn`
fallback. Opt-in Apache-2.0 experimental sm_120 specs (`ZenAttention` NVFP4 KV
+ 8-bit newest frame, `SuBitKV` hard byte cap) require `SSIM >= 0.96` &
`LPIPS <= 0.05` vs SDPA.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any

BANNED_ATTENTION_BACKENDS: tuple[str, ...] = ("sageattn3" + "_blackwell",)
BANNED_QUANT_PACKAGES: tuple[str, ...] = ("wan_FP4" + "_Modifications",)
DEFAULT_ATTENTION_BACKEND: str = "sdpa"
DEFAULT_FALLBACK_CHAIN: tuple[str, ...] = ("sdpa", "see_attn_kernel_free")
MIN_BENCHMARK_SSIM: float = 0.96
MAX_BENCHMARK_LPIPS: float = 0.05


@dataclass(frozen=True)
class AttentionBackendSpec:
    """Declarative capability, license, and quality-gate contract per attention backend."""

    backend_id: str
    display_name: str
    license_id: str
    kernel_free: bool
    target_arch: str
    kv_quant: str
    newest_frame_bits: int
    hard_byte_cap_mib: int | None
    default_eligible: bool
    opt_in_only: bool
    min_ssim_vs_sdpa: float = MIN_BENCHMARK_SSIM
    max_lpips_vs_sdpa: float = MAX_BENCHMARK_LPIPS
    cli_flag: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        json.dumps(payload, allow_nan=False)
        return payload


ATTENTION_BACKEND_SPECS: dict[str, AttentionBackendSpec] = {
    "sdpa": AttentionBackendSpec(
        "sdpa", "PyTorch SDPA", "BSD-3-Clause", True, "any", "none", 16, None, True, False,
        cli_flag="--use-pytorch-cross-attention",
        notes="Baseline reference attention for SSIM/LPIPS regression gating.",
    ),
    "sage_attention_2_auto": AttentionBackendSpec(
        "sage_attention_2_auto", "SageAttention2 (auto)", "Apache-2.0", False, "sm_120", "qk_int8_pv_fp16",
        16, None, True, False, cli_flag="--use-sage-attention",
        notes="Safe default accelerated path on Blackwell sm_120.",
    ),
    "see_attn_kernel_free": AttentionBackendSpec(
        "see_attn_kernel_free", "SEE-Attn (kernel-free fallback)", "Apache-2.0", True, "any", "none",
        16, None, True, False, notes="Zero-custom-kernel fallback when Triton/CUDA kernels are unavailable.",
    ),
    "zen_attention_nvfp4_kv": AttentionBackendSpec(
        "zen_attention_nvfp4_kv", "ZenAttention (sm_120 NVFP4 KV + 8-bit newest frame)", "Apache-2.0",
        False, "sm_120", "nvfp4_kv_int8_newest", 8, None, False, True,
        notes="Opt-in benchmark spec gated by SSIM >= 0.96 and LPIPS <= 0.05 vs SDPA.",
    ),
    "subit_kv": AttentionBackendSpec(
        "subit_kv", "SuBitKV (sm_120 hard byte cap)", "Apache-2.0", False, "sm_120", "subit_capped",
        8, 256, False, True, notes="Opt-in benchmark spec enforcing a hard KV byte cap gated vs SDPA.",
    ),
}


def evaluate_attention_quality_gate(
    ssim_vs_sdpa: float,
    lpips_vs_sdpa: float,
    *,
    min_ssim: float = MIN_BENCHMARK_SSIM,
    max_lpips: float = MAX_BENCHMARK_LPIPS,
) -> dict[str, Any]:
    """Gate experimental attention kernels against SDPA (`SSIM >= 0.96`, `LPIPS <= 0.05`)."""
    s_val, l_val = float(ssim_vs_sdpa), float(lpips_vs_sdpa)
    if not (math.isfinite(s_val) and math.isfinite(l_val)):
        res = {
            "passed": False, "reason": "non_finite_benchmark_metric",
            "min_ssim": round(float(min_ssim), 6), "max_lpips": round(float(max_lpips), 6),
            "ssim_vs_sdpa": None, "lpips_vs_sdpa": None,
        }
        json.dumps(res, allow_nan=False)
        return res
    reasons: list[str] = []
    if s_val < float(min_ssim):
        reasons.append(f"ssim_below_min:{s_val:.4f}<{float(min_ssim):.4f}")
    if l_val > float(max_lpips):
        reasons.append(f"lpips_above_max:{l_val:.4f}>{float(max_lpips):.4f}")
    res = {
        "passed": not reasons,
        "reason": "ok" if not reasons else ",".join(reasons),
        "min_ssim": round(float(min_ssim), 6), "max_lpips": round(float(max_lpips), 6),
        "ssim_vs_sdpa": round(s_val, 6), "lpips_vs_sdpa": round(l_val, 6),
    }
    json.dumps(res, allow_nan=False)
    return res


def assert_not_banned(backend_id: str, *, quant_mod: str | None = None) -> None:
    """Reject banned attention backends and banned FP4 modification packages."""
    low_b = str(backend_id or "").strip().lower()
    for tok in BANNED_ATTENTION_BACKENDS:
        if tok.lower() in low_b:
            raise ValueError(f"Banned attention backend rejected: {backend_id!r}")
    if quant_mod:
        low_q = str(quant_mod).strip().lower()
        for tok in BANNED_QUANT_PACKAGES:
            if tok.lower() in low_q:
                raise ValueError(f"Banned quantization modification rejected: {quant_mod!r}")


def resolve_attention_policy(
    preferred: str = "auto",
    *,
    target_arch: str = "sm_120",
    sage_available: bool = True,
    opt_in_experimental: bool = False,
    benchmark_ssim: float | None = None,
    benchmark_lpips: float | None = None,
    quant_mod: str | None = None,
) -> dict[str, Any]:
    """Resolve a safe attention backend enforcing banned-list and quality gates."""
    req = str(preferred or "auto").strip().lower()
    assert_not_banned(req, quant_mod=quant_mod)
    if req == "auto":
        spec = ATTENTION_BACKEND_SPECS["sage_attention_2_auto" if sage_available else DEFAULT_ATTENTION_BACKEND]
        gate: dict[str, Any] = {"passed": True, "reason": "default_safe_backend"}
    else:
        if req not in ATTENTION_BACKEND_SPECS:
            raise ValueError(f"Unknown attention backend {preferred!r}; allowed: {sorted(ATTENTION_BACKEND_SPECS)}")
        spec = ATTENTION_BACKEND_SPECS[req]
        if spec.opt_in_only:
            if not opt_in_experimental:
                raise ValueError(f"Experimental backend {spec.backend_id!r} requires opt_in_experimental=True")
            if benchmark_ssim is None or benchmark_lpips is None:
                raise ValueError(f"Experimental backend {spec.backend_id!r} requires benchmark_ssim and benchmark_lpips")
            gate = evaluate_attention_quality_gate(
                benchmark_ssim, benchmark_lpips, min_ssim=spec.min_ssim_vs_sdpa, max_lpips=spec.max_lpips_vs_sdpa,
            )
            if not gate["passed"]:
                raise ValueError(f"Experimental backend {spec.backend_id!r} failed SDPA quality gate: {gate['reason']}")
        else:
            gate = {"passed": True, "reason": "default_safe_backend"}
    out = {
        "selected": spec.to_dict(),
        "target_arch": str(target_arch or "sm_120"),
        "fallback_chain": list(DEFAULT_FALLBACK_CHAIN),
        "quality_gate": gate,
        "banned_backends_checked": list(BANNED_ATTENTION_BACKENDS),
        "banned_quant_checked": list(BANNED_QUANT_PACKAGES),
    }
    json.dumps(out, allow_nan=False)
    return out


__all__ = [
    "ATTENTION_BACKEND_SPECS", "AttentionBackendSpec", "BANNED_ATTENTION_BACKENDS",
    "BANNED_QUANT_PACKAGES", "DEFAULT_ATTENTION_BACKEND", "DEFAULT_FALLBACK_CHAIN",
    "MAX_BENCHMARK_LPIPS", "MIN_BENCHMARK_SSIM", "assert_not_banned",
    "evaluate_attention_quality_gate", "resolve_attention_policy",
]
