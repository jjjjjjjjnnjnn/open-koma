"""Zero-third-party native in-process 4-stage film engine (zero HTTP daemons).

Zero top-level torch or external ML imports. Orchestrates Stage 0..3 strictly
sequentially inside `VRAMStageGuard`, forbidding external Ollama/LM Studio/ComfyUI
HTTP calls under default `NativeExecutionPolicy`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from koma_h3.runtime.backend_registry import select_backend
from koma_h3.runtime.chain_bridge import compute_timeline_duration_ledger
from koma_h3.runtime.compositor_fx import (
    PackagingOverlayItem,
    PackagingTimelineSpec,
    validate_packaging_readability,
)
from koma_h3.runtime.native_av_ops import (
    LayerStreamBudgetPlanner,
    MOSAICacheScheduler,
    MultiShotNarrativeRoPE,
    NativePrefixMaskSchedule,
    SinkFrameRoPEPhaseShift,
    WindowPromptSpanPlanner,
)
from koma_h3.runtime.native_llm import NativeLocalCreativeWriter
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy, VRAMStageGuard
from koma_h3.wish_brain.anime_acting_grammar import EFF_DPS_TARGET_BAND
from koma_h3.wish_brain.concept_divergent import generate_divergent_concepts
from koma_h3.wish_brain.director_ir import compile_director_ir, validate_director_ir
from koma_h3.wish_brain.intent_parser import parse_wish
from koma_h3.wish_brain.world_state_ledger import WorldStateLedger


RENDER_STATUS_PLAN_ONLY = "plan_only"
RENDER_STATUS_REQUIRES_RENDERER = "plan_only_requires_external_legacy_or_in_process_dit"


def build_native_plan_extras(
    ir: Any,
    *,
    render_status: str = RENDER_STATUS_PLAN_ONLY,
    native_llm_load_error: str = "",
) -> dict[str, Any]:
    """Derive honest plan-only artifacts (RoPE, prompt windows, duration ledger, risk, packaging) from a DirectorIR.

    No pixels are rendered here: `pixels_rendered` is always `False` and
    `in_process_dit_available` stays `False` until a real in-process DiT runner exists.
    """
    # Lazy import: `koma_h3.harness` re-exports AnytimeDirector, which imports this module.
    from koma_h3.harness.surgical_repair import select_risk_segment_first

    blocks = list(ir.blocks)
    frame_counts = [int(b.frame_count) for b in blocks]
    rope = MultiShotNarrativeRoPE.compute_narrative_rope_schedule(frame_counts)
    windows = WindowPromptSpanPlanner.build_temporal_prompt_windows(
        [
            {
                "shot_id": b.block_id,
                "frame_count": int(b.frame_count),
                "prompt": f"{b.role}: {b.speaker_id} / {b.emotion} / {b.camera_framing}",
            }
            for b in blocks
        ]
    )
    transitions: list[dict[str, Any]] = []
    for b in blocks[:-1]:
        t_out = str(b.transition_out or "").lower()
        if "dissolve" in t_out or "crossfade" in t_out:
            transitions.append({"kind": "overlap_transition", "duration_s": 0.5, "from_index": int(b.index)})
        else:
            transitions.append({"kind": "hard_cut", "duration_s": 0.0, "from_index": int(b.index)})
    ledger = compute_timeline_duration_ledger([float(b.duration_s) for b in blocks], transitions)
    risk_idx = int(select_risk_segment_first(blocks))

    # Dialogue subtitles are packaging overlays, isolated from every AI generation prompt.
    cursor = 0.0
    overlay_items: list[PackagingOverlayItem] = []
    for b in blocks:
        text = str(b.dialogue_zh or "").strip()
        if text:
            overlay_items.append(
                PackagingOverlayItem(
                    item_id=f"sub_{b.block_id}",
                    text=text,
                    start_s=round(cursor, 4),
                    duration_s=round(float(b.duration_s), 4),
                )
            )
        cursor += float(b.duration_s)
    packaging_spec = PackagingTimelineSpec(
        items=tuple(overlay_items),
        fps=int(ir.fps),
        total_duration_s=round(cursor, 4),
    )
    packaging_audit = validate_packaging_readability(packaging_spec)

    return {
        "render_status": str(render_status),
        "pixels_rendered": False,
        "in_process_dit_available": False,
        "native_llm_load_error": str(native_llm_load_error or ""),
        "narrative_rope_schedule": rope,
        "temporal_prompt_windows": windows,
        "timeline_duration_ledger": ledger,
        "risk_segment_first_idx": risk_idx,
        "packaging_audit": packaging_audit,
    }


class NativeFilmEngine:
    """Strictly sequential in-process 4-stage wish-to-plan engine (renders no pixels yet)."""

    def plan_existing_ir(
        self,
        ir: Any,
        *,
        dry_run: bool = True,
        render_status: str = RENDER_STATUS_PLAN_ONLY,
        native_llm_load_error: str = "",
    ) -> dict[str, Any]:
        """Build the plan-only extras for an already compiled DirectorIR under one VRAM stage guard."""
        guard = VRAMStageGuard(policy=self.policy, vram_probe_fn=self._vram_probe_fn)
        plan = guard.run_stage(
            "stage_plan_from_ir",
            "native_plan_from_ir",
            lambda: build_native_plan_extras(
                ir,
                render_status=render_status,
                native_llm_load_error=native_llm_load_error,
            ),
        )
        out = dict(plan)
        out["dry_run"] = bool(dry_run)
        out["stages"] = [r.to_dict() for r in guard.records]
        json.dumps(out, ensure_ascii=False, allow_nan=False)
        return out

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        vram_probe_fn: Any | None = None,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        self._vram_probe_fn = vram_probe_fn

    def run_wish_native(
        self,
        wish_text: str,
        *,
        resolution: str = "720p",
        backend: str = "minimax_h3",
        apache_only: bool = False,
        gguf_path: Path | str | None = None,
        dry_run: bool = True,
        max_rewrites: int = 3,
    ) -> dict[str, Any]:
        """Compile a wish end-to-end strictly in-process with zero external daemons."""
        if gguf_path is not None:
            self.policy.assert_no_external_url(str(gguf_path))

        # Treat a 7400 MiB usable budget on an 8 GB GPU as eligible for 8 GB backends.
        eff_vram_gb = max(8.0, self.policy.vram_budget_mib / 1024.0) if self.policy.vram_budget_mib >= 7000 else (
            self.policy.vram_budget_mib / 1024.0
        )
        backend_spec = select_backend(backend=backend, vram_gb=eff_vram_gb, apache_only=apache_only)
        temporal_grid = backend_spec.temporal_grid()
        guard = VRAMStageGuard(policy=self.policy, vram_probe_fn=self._vram_probe_fn)

        # Stage 0: Creative brain (in-process GGUF or deterministic fallback) -> unload immediately.
        writer = NativeLocalCreativeWriter(gguf_path=gguf_path, policy=self.policy)
        stage0_state: dict[str, Any] = {}

        def _run_stage_0() -> dict[str, Any]:
            spec = parse_wish(
                wish_text,
                resolution=resolution,
                backend=backend_spec.backend_id,
                apache_only=apache_only,
            )
            ledger = WorldStateLedger()
            anchors = ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
            divergent = generate_divergent_concepts(spec, k=5)
            ir = compile_director_ir(
                spec,
                divergent.winner,
                cast_anchors=anchors,
                strict_anti_ai=True,
                temporal_grid=temporal_grid,
                world_ledger=ledger,
                writer=writer,
                offline_story=True,
            )
            ir_val = validate_director_ir(ir)
            writer_kind = writer.writer_kind
            stage0_state["spec"] = spec
            stage0_state["ir"] = ir
            stage0_state["ir_val"] = ir_val
            stage0_state["writer_kind"] = writer_kind
            return {"writer_kind": writer_kind, "ir_valid": bool(ir_val["valid"])}

        guard.run_stage("stage_0_creative_brain", "native_llm", _run_stage_0, unload_fn=writer.unload)

        spec = stage0_state["spec"]
        ir = stage0_state["ir"]
        ir_val = stage0_state["ir_val"]

        # Stage 1: Native keyframe plan (in-process, zero ComfyUI HTTP).
        def _run_stage_1() -> dict[str, Any]:
            first_cs = ir.color_script[0]["color_script"] if ir.color_script else {}
            return {
                "backend_mode": "native_in_process_keyframe",
                "width": ir.width,
                "height": ir.height,
                "target_width": ir.target_width,
                "target_height": ir.target_height,
                "primary_palette": str(first_cs.get("palette_name") or ""),
                "dominant_hex": str(first_cs.get("dominant_hex") or ""),
                "active_props": list((ir.story_script or {}).get("active_props") or ()),
                "dry_run": bool(dry_run),
            }

        keyframe_plan = guard.run_stage("stage_1_keyframe_plan", "native_keyframe", _run_stage_1)

        # Stage 2: Native AV stream plan (layer stream + prefix mask + RoPE phase + MOSAICache).
        def _run_stage_2() -> dict[str, Any]:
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
                        total_frames=blk.frame_count,
                        overlap_frames=ov,
                        fps=blk.fps,
                    )
                )
                rope_plans.append(
                    SinkFrameRoPEPhaseShift.compute_block_phase_offsets(
                        block_index=idx,
                        frames_per_block=blk.frame_count,
                        overlap_frames=ov,
                    )
                )
                mosaic_plans.append(
                    MOSAICacheScheduler.compute_cache_schedule(
                        steps=ir.steps,
                        flat_cel_hint=0.80,
                        max_consecutive_skip=1,
                    )
                )
            return {
                "layer_stream_plan": layer_plan,
                "prefix_mask_plan": prefix_plans,
                "rope_phase_plan": rope_plans,
                "mosaic_cache_plan": mosaic_plans,
                "native_cuda_kernels": cuda_kernels,
            }

        stage2_out = guard.run_stage("stage_2_av_stream_plan", "native_av_stream", _run_stage_2)

        # Stage 3: Voice (EmoPilot + synthetic/CC0 guard) + chain_bridge + cadence + spandrel 4K + motion_qa.
        def _run_stage_3() -> dict[str, Any]:
            return {
                "voice_policy": {
                    "require_synthetic_or_cc0_anchor": True,
                    "emopilot_cues": [
                        str(b.acting_route.get("acting_cue_emopilot") or "") for b in ir.blocks
                    ],
                },
                "chain_bridge_audio": {
                    "target_dbfs": -18.0,
                    "max_gain_db": 10.0,
                    "peak_ceiling_dbtp": -2.0,
                    "pre_aac_headroom_db": 0.5,
                    "effective_peak_ceiling_dbfs": -2.5,
                },
                "cadence_target": {
                    "mode": "on-2s",
                    "target_eff_dps_band": [EFF_DPS_TARGET_BAND[0], EFF_DPS_TARGET_BAND[1]],
                },
                "upscale_4k_backend": "spandrel_in_process",
                "planned_holds": [[round(float(a), 4), round(float(b), 4)] for a, b in ir.planned_holds],
                "dry_run": bool(dry_run),
            }

        voice_finish_plan = guard.run_stage(
            "stage_3_voice_finish_plan",
            "native_voice_finish",
            _run_stage_3,
        )
        plan_extras = build_native_plan_extras(ir, native_llm_load_error=writer.last_load_error)

        story_critic = dict(ir.story_critic) if ir.story_critic is not None else {"passed": True}
        all_unloaded = all(rec.unloaded_cleanly for rec in guard.records)
        verified_pass = bool(ir_val["valid"]) and bool(story_critic.get("passed", True)) and all_unloaded

        result: dict[str, Any] = {
            "schema_version": "1.0",
            "execution_mode": "native_in_process",
            "external_daemons_called": 0,
            "dry_run": bool(dry_run),
            "max_rewrites": int(max_rewrites),
            "policy": self.policy.to_dict(),
            "native_writer_kind": stage0_state["writer_kind"],
            "selected_backend": backend_spec.to_dict(),
            "stages": [r.to_dict() for r in guard.records],
            "story_critic": story_critic,
            "director_ir": ir.to_dict(),
            "ir_validation": ir_val,
            "keyframe_plan": keyframe_plan,
            "layer_stream_plan": stage2_out["layer_stream_plan"],
            "prefix_mask_plan": stage2_out["prefix_mask_plan"],
            "rope_phase_plan": stage2_out["rope_phase_plan"],
            "mosaic_cache_plan": stage2_out["mosaic_cache_plan"],
            "voice_finish_plan": voice_finish_plan,
            "native_cuda_kernels": stage2_out["native_cuda_kernels"],
            **plan_extras,
            "verified_pass": verified_pass,
        }
        # Guarantee strict RFC-8259 JSON serializability before returning.
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        return result


__all__ = [
    "NativeFilmEngine",
]
