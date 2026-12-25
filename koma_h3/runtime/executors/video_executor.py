"""Stage 2 plan-only AV diffusion planner (Apache-2.0, zero heavy top-level imports)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from koma_h3.contracts_types import StageExecutionReport
from koma_h3.runtime.native_av_ops import (
    LayerStreamBudgetPlanner,
    MOSAICacheScheduler,
    NativePrefixMaskSchedule,
    SinkFrameRoPEPhaseShift,
)
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy


class PlanOnlyAVDiffusionExecutor:
    """Honest Stage 2 planner emitting streaming VRAM, prefix mask, RoPE, and cache plans."""

    def __init__(self, policy: NativeExecutionPolicy | None = None) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()

    def execute_diffusion(
        self,
        ir: Any,
        *,
        keyframe_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        _ = (keyframe_report, out_dir, dry_run)
        layer_plan = LayerStreamBudgetPlanner.plan_layer_streaming(
            vram_budget_mib=self.policy.vram_budget_mib
        )
        cuda_kernels = LayerStreamBudgetPlanner.probe_native_cuda_kernels()
        prefix_plans: list[dict[str, Any]] = []
        rope_plans: list[dict[str, Any]] = []
        mosaic_plans: list[dict[str, Any]] = []
        for idx, blk in enumerate(ir.blocks):
            ov = min(39, max(0, blk.frame_count - 1))
            prefix_plans.append(
                NativePrefixMaskSchedule.build_prefix_mask(
                    total_frames=blk.frame_count, overlap_frames=ov, fps=blk.fps,
                )
            )
            rope_plans.append(
                SinkFrameRoPEPhaseShift.compute_block_phase_offsets(
                    block_index=idx, frames_per_block=blk.frame_count, overlap_frames=ov,
                )
            )
            mosaic_plans.append(
                MOSAICacheScheduler.compute_cache_schedule(
                    steps=ir.steps, flat_cel_hint=0.80, max_consecutive_skip=1,
                )
            )
        return StageExecutionReport(
            stage_id="stage_2_av_diffusion",
            status="plan_only",
            backend_id="native_av_stream_planner",
            artifacts={
                "layer_stream_plan": layer_plan,
                "prefix_mask_plan": prefix_plans,
                "rope_phase_plan": rope_plans,
                "mosaic_cache_plan": mosaic_plans,
                "native_cuda_kernels": cuda_kernels,
            },
            metrics={
                "block_count": len(ir.blocks),
                "cuda_kernels_ready": bool(cuda_kernels.get("comfy_kitchen_available", False)),
            },
            error="",
        )


__all__ = ["PlanOnlyAVDiffusionExecutor"]
