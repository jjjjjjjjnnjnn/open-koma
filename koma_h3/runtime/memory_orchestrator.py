"""3-stage sequential memory orchestration & VRAM/RAM telemetry for MiniMax-H3.

Zero top-level torch import. Models ComfyUI's `/free` barrier protocol and
`comfy/model_prefetch.py` `prefetch_dynamic_vbars` transformer_options contract.
Re-exports telemetry probes from `_mem_probes` and block rendering from `_mem_render`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import time
from typing import Any, Callable

from koma_h3.runtime._mem_probes import (
    MemoryTelemetrySampler,
    free_comfy_memory,
    probe_gpu_memory,
    probe_host_ram,
)
from koma_h3.runtime._mem_render import render_wish_block


@dataclass(frozen=True)
class StageSpec:
    name: str
    cache_key: str
    free_after: bool = True
    can_skip_if_cached: bool = False
    vram_budget_mib: int = 7600
    ram_budget_mib: int = 26000
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StagePlan:
    cache_key: str
    stages: tuple[StageSpec, ...]
    prefetch_config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "stages": [asdict(s) for s in self.stages],
            "prefetch_config": dict(self.prefetch_config),
        }


@dataclass
class StageResult:
    name: str
    skipped: bool
    wall_s: float
    freed_after: bool
    vram_before_mib: float | None = None
    vram_after_mib: float | None = None
    ram_before_mib: float | None = None
    ram_after_mib: float | None = None
    output: Any = None


def compute_conditioning_cache_key(
    *,
    prompt: str,
    width: int,
    height: int,
    length: int,
    clip_model_id: str,
    ref_assets: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Compute deterministic SHA-256 cache key for H3 Qwen3-VL conditioning."""
    payload = {
        "schema": "koma_h3_cond_v1",
        "prompt": str(prompt),
        "width": int(width),
        "height": int(height),
        "length": int(length),
        "clip_model_id": str(clip_model_id),
        "ref_assets": sorted(
            [
                {
                    "kind": str(a.get("kind") or "image"),
                    "id": str(a.get("id") or a.get("name") or ""),
                    "sha256": str(a.get("sha256") or ""),
                }
                for a in (ref_assets or [])
            ],
            key=lambda x: (x["kind"], x["id"], x["sha256"]),
        ),
        "extra": extra or {},
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def build_prefetch_vbars_config(
    *,
    enabled: bool = True,
    vram_ceiling_mib: int = 7600,
    ram_ceiling_mib: int = 26000,
    async_streams: int = 2,
    enable_cuda_graphs: bool = False,
    fast_disk: bool = True,
    dit_loader: str = "UnetLoaderGGUFDynamicVRAM",
) -> dict[str, Any]:
    """Return ComfyUI `comfy/model_prefetch.py` compatible prefetch configuration."""
    return {
        "prefetch_dynamic_vbars": bool(enabled),
        "vram_ceiling_mib": max(1024, int(vram_ceiling_mib)),
        "ram_ceiling_mib": max(4096, int(ram_ceiling_mib)),
        "async_streams": max(0, int(async_streams)),
        "enable_cuda_graphs": bool(enable_cuda_graphs),
        "fast_disk": bool(fast_disk),
        "dit_loader": str(dit_loader),
    }


def build_comfy_launch_args(
    *,
    port: int = 8188,
    listen: str = "127.0.0.1",
    use_sage_attention: bool = True,
    cache_none: bool = True,
    fast_disk: bool = False,
    disable_auto_launch: bool = True,
    reserve_vram_gb: float | None = None,
) -> list[str]:
    """Build ComfyUI CLI flags tuned for 8GB VRAM + 32GB RAM DynamicVRAM execution."""
    flags = ["--windows-standalone-build"]
    if disable_auto_launch:
        flags.append("--disable-auto-launch")
    if use_sage_attention:
        flags.append("--use-sage-attention")
    if cache_none:
        flags.append("--cache-none")
    if fast_disk:
        flags.append("--fast-disk")
    if reserve_vram_gb is not None:
        flags.extend(["--reserve-vram", f"{float(reserve_vram_gb):.2f}"])
    flags.extend(["--listen", str(listen), "--port", str(int(port))])
    return flags


def build_three_stage_plan(
    cache_key: str,
    *,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    has_cached_cond: bool = False,
    vram_budget_mib: int = 7600,
    ram_budget_mib: int = 26000,
    prefetch_dynamic_vbars: bool = True,
) -> StagePlan:
    """Build 3-stage sequential isolation plan: encode -> /free, sample -> /free, decode_av."""
    dims = {"width": int(width), "height": int(height), "length": int(length)}
    stages = (
        StageSpec(
            name="encode",
            cache_key=cache_key,
            free_after=True,
            can_skip_if_cached=bool(has_cached_cond),
            vram_budget_mib=int(vram_budget_mib),
            ram_budget_mib=int(ram_budget_mib),
            metadata={**dims, "models": ["qwen3vl_32b", "video_vae_enc", "audio_vae_enc"]},
        ),
        StageSpec(
            name="sample",
            cache_key=cache_key,
            free_after=True,
            can_skip_if_cached=False,
            vram_budget_mib=int(vram_budget_mib),
            ram_budget_mib=int(ram_budget_mib),
            metadata={**dims, "models": ["minimax_h3_dit", "turbo_lora"]},
        ),
        StageSpec(
            name="decode_av",
            cache_key=cache_key,
            free_after=False,
            can_skip_if_cached=False,
            vram_budget_mib=int(vram_budget_mib),
            ram_budget_mib=int(ram_budget_mib),
            metadata={**dims, "models": ["video_vae_dec", "audio_vae_dec"]},
        ),
    )
    prefetch = build_prefetch_vbars_config(
        enabled=prefetch_dynamic_vbars,
        vram_ceiling_mib=vram_budget_mib,
        ram_ceiling_mib=ram_budget_mib,
    )
    return StagePlan(cache_key=cache_key, stages=stages, prefetch_config=prefetch)


class SequentialStageExecutor:
    """Execute a `StagePlan` sequentially with explicit `/free` memory barriers."""

    def __init__(
        self,
        *,
        free_fn: Callable[[], bool] | None = None,
        probe_gpu_fn: Callable[[], dict[str, Any]] = probe_gpu_memory,
        probe_ram_fn: Callable[[], dict[str, Any]] = probe_host_ram,
    ) -> None:
        self._free_fn = free_fn
        self._probe_gpu = probe_gpu_fn
        self._probe_ram = probe_ram_fn

    def run(
        self,
        plan: StagePlan,
        stage_fns: dict[str, Callable[[StageSpec, dict[str, Any]], Any]],
    ) -> list[StageResult]:
        results: list[StageResult] = []
        context: dict[str, Any] = {"cache_key": plan.cache_key, "prefetch": plan.prefetch_config}
        for stage in plan.stages:
            gpu_before = self._probe_gpu()
            ram_before = self._probe_ram()
            t0 = time.monotonic()
            skipped = bool(stage.can_skip_if_cached)
            output = None
            if not skipped:
                if stage.name not in stage_fns:
                    raise KeyError(f"Missing stage executor function for {stage.name!r}")
                output = stage_fns[stage.name](stage, context)
                context[stage.name] = output
            freed = False
            if stage.free_after and self._free_fn is not None:
                freed = bool(self._free_fn())
            wall_s = round(time.monotonic() - t0, 4)
            gpu_after = self._probe_gpu()
            ram_after = self._probe_ram()
            results.append(
                StageResult(
                    name=stage.name,
                    skipped=skipped,
                    wall_s=wall_s,
                    freed_after=freed,
                    vram_before_mib=gpu_before.get("used_mib"),
                    vram_after_mib=gpu_after.get("used_mib"),
                    ram_before_mib=ram_before.get("used_mib"),
                    ram_after_mib=ram_after.get("used_mib"),
                    output=output,
                )
            )
        return results


__all__ = [
    "MemoryTelemetrySampler",
    "SequentialStageExecutor",
    "StagePlan",
    "StageResult",
    "StageSpec",
    "build_comfy_launch_args",
    "build_prefetch_vbars_config",
    "build_three_stage_plan",
    "compute_conditioning_cache_key",
    "free_comfy_memory",
    "probe_gpu_memory",
    "probe_host_ram",
    "render_wish_block",
]
