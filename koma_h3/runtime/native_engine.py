"""Zero-third-party native in-process 4-stage film engine (zero HTTP daemons).

Zero top-level torch or external ML imports. Orchestrates Stage 0..3 strictly
sequentially inside `VRAMStageGuard`, forbidding external Ollama/LM Studio/ComfyUI
HTTP calls under default `NativeExecutionPolicy`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import json
from pathlib import Path
from typing import Any

from koma_h3.contracts import (
    AVDiffusionExecutorProtocol,
    KeyframeExecutorProtocol,
    StageExecutionReport,
    VideoFinishExecutorProtocol,
    VoiceSynthesisExecutorProtocol,
    summarize_stage_render_status,
)
from koma_h3.runtime.backend_registry import select_backend
from koma_h3.runtime.chain_bridge import compute_timeline_duration_ledger
from koma_h3.runtime.compositor_fx import (
    PackagingOverlayItem,
    PackagingTimelineSpec,
    validate_packaging_readability,
)
from koma_h3.runtime.native_av_ops import (
    MultiShotNarrativeRoPE,
    WindowPromptSpanPlanner,
)
from koma_h3.runtime.native_executors import (
    NativeVideoFinishExecutor,
    NativeVoiceSynthesisExecutor,
    PlanOnlyAVDiffusionExecutor,
    PlanOnlyKeyframeExecutor,
)
from koma_h3.runtime.native_av_diffusion import NativeDiffusersAVExecutor
from koma_h3.runtime.native_keyframe import NativeDiffusersKeyframeExecutor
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
        keyframe_executor: KeyframeExecutorProtocol | None = None,
        diffusion_executor: AVDiffusionExecutorProtocol | None = None,
        voice_executor: VoiceSynthesisExecutorProtocol | None = None,
        finish_executor: VideoFinishExecutorProtocol | None = None,
        enable_native_keyframe: bool = False,
        enable_native_diffusion: bool = False,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        self._vram_probe_fn = vram_probe_fn
        if keyframe_executor is not None:
            self._keyframe_executor: KeyframeExecutorProtocol = keyframe_executor
        elif enable_native_keyframe:
            self._keyframe_executor = NativeDiffusersKeyframeExecutor(policy=self.policy)
        else:
            # Default remains PlanOnlyKeyframeExecutor so existing callers stay unchanged.
            self._keyframe_executor = PlanOnlyKeyframeExecutor()
        if diffusion_executor is not None:
            self._diffusion_executor: AVDiffusionExecutorProtocol = diffusion_executor
        elif enable_native_diffusion:
            self._diffusion_executor = NativeDiffusersAVExecutor(policy=self.policy)
        else:
            # Default remains PlanOnlyAVDiffusionExecutor so existing callers stay unchanged.
            self._diffusion_executor = PlanOnlyAVDiffusionExecutor(policy=self.policy)
        self._voice_executor: VoiceSynthesisExecutorProtocol = (
            voice_executor if voice_executor is not None else NativeVoiceSynthesisExecutor(policy=self.policy)
        )
        self._finish_executor: VideoFinishExecutorProtocol = (
            finish_executor if finish_executor is not None else NativeVideoFinishExecutor(policy=self.policy)
        )

    def run_bounded_repair_loop(
        self,
        defect_traces: Sequence[Any],
        repair_fn: Any = None,
        *,
        max_attempts_per_defect: int = 2,
        max_total_repairs: int = 4,
    ) -> dict[str, Any]:
        """Run or plan a bounded surgical repair loop with strict retry caps.

        Lazily imports `BoundedRepairExecutor` from `koma_h3.harness.surgical_repair`
        and adapts cleanly across constructor/method signatures. Falls back to a
        bounded `build_repair_plan` ledger when the executor class is unavailable.
        """
        per_cap = max(1, int(max_attempts_per_defect))
        total_cap = max(1, int(max_total_repairs))
        traces = list(defect_traces or ())

        from koma_h3.harness import surgical_repair as _sr

        exec_cls = getattr(_sr, "BoundedRepairExecutor", None)
        if exec_cls is not None:
            init_sig = inspect.signature(exec_cls)
            init_kwargs: dict[str, Any] = {}
            for name, val in (
                ("max_attempts_per_defect", per_cap),
                ("max_total_repairs", total_cap),
            ):
                if name in init_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in init_sig.parameters.values()
                ):
                    init_kwargs[name] = val
            executor = exec_cls(**init_kwargs)
            if repair_fn is None and callable(getattr(executor, "plan_repairs", None)):
                planned = executor.plan_repairs(traces)
                directives = [
                    item.to_dict() if hasattr(item, "to_dict") and callable(item.to_dict) else item
                    for item in (planned or ())
                ]
                out: Any = {
                    "status": "plan_only",
                    "max_attempts_per_defect": per_cap,
                    "max_total_repairs": total_cap,
                    "directives": directives,
                }
            else:
                run_fn = getattr(executor, "run")
                run_sig = inspect.signature(run_fn)
                run_kwargs: dict[str, Any] = {}
                for name, val in (
                    ("max_attempts_per_defect", per_cap),
                    ("max_total_repairs", total_cap),
                ):
                    if name in run_sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in run_sig.parameters.values()
                    ):
                        run_kwargs[name] = val
                eff_repair_fn = repair_fn if repair_fn is not None else (lambda *_a, **_kw: {"accepted": False})
                if "repair_fn" in run_sig.parameters:
                    out = run_fn(traces, repair_fn=eff_repair_fn, **run_kwargs)
                else:
                    out = run_fn(traces, eff_repair_fn, **run_kwargs)
            if hasattr(out, "to_dict") and callable(out.to_dict):
                ledger: dict[str, Any] = dict(out.to_dict())
            elif isinstance(out, dict):
                ledger = dict(out)
            else:
                ledger = {"status": "completed", "result": out}
            json.dumps(ledger, ensure_ascii=False, allow_nan=False)
            return ledger

        plan = _sr.build_repair_plan(
            traces,
            attempt=1,
            max_attempts=per_cap,
        )
        directives = list(plan.get("directives") or ())
        bounded = directives[:total_cap]
        fallback_ledger: dict[str, Any] = {
            "status": "fallback_plan_only",
            "max_attempts_per_defect": per_cap,
            "max_total_repairs": total_cap,
            "total_repairs_scheduled": len(bounded),
            "escalated_overflow_count": max(0, len(directives) - len(bounded)),
            "needs_repair": bool(directives),
            "blind_reroll_allowed": False,
            "directives": bounded,
            "escalation": plan.get("escalation") or ("human_review_required" if len(directives) > total_cap else None),
        }
        json.dumps(fallback_ledger, ensure_ascii=False, allow_nan=False)
        return fallback_ledger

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
        out_dir: Path | str | None = None,
        input_video: Path | str | None = None,
        offline_story: bool = True,
    ) -> dict[str, Any]:
        """Compile and optionally execute Stage 0..3 strictly in-process with zero external daemons."""
        if gguf_path is not None:
            self.policy.assert_no_external_url(str(gguf_path))

        out_path = Path(out_dir) if out_dir is not None else None
        in_vid_path = Path(input_video) if input_video is not None else None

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

        def _run_stage_0() -> StageExecutionReport:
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
                offline_story=bool(offline_story),
            )
            ir_val = validate_director_ir(ir)
            writer_kind = writer.writer_kind
            stage0_report = writer.stage_report()
            stage0_state["spec"] = spec
            stage0_state["ir"] = ir
            stage0_state["ir_val"] = ir_val
            stage0_state["writer_kind"] = writer_kind
            stage0_state["load_error"] = writer.last_load_error
            return stage0_report

        s0_report = guard.run_stage("stage_0_creative_brain", "native_llm", _run_stage_0, unload_fn=writer.unload)

        ir = stage0_state["ir"]
        ir_val = stage0_state["ir_val"]

        # Stage 1: Keyframe executor
        s1_report = guard.run_stage(
            "stage_1_keyframe_plan",
            "native_keyframe",
            lambda: self._keyframe_executor.execute_keyframe(ir, out_dir=out_path, dry_run=dry_run),
        )

        # Stage 2: AV diffusion executor
        s2_report = guard.run_stage(
            "stage_2_av_stream_plan",
            "native_av_stream",
            lambda: self._diffusion_executor.execute_diffusion(
                ir,
                keyframe_report=s1_report,
                out_dir=out_path,
                dry_run=dry_run,
            ),
        )

        # Stage 3: Voice synthesis & video finish run sequentially under a single Stage-3 guard
        # so the 4-stage VRAM lifecycle invariant holds while stage_reports stays granular.
        def _run_stage_3() -> tuple[StageExecutionReport, StageExecutionReport]:
            v_rep = self._voice_executor.execute_voice(ir, out_dir=out_path, dry_run=dry_run)
            f_rep = self._finish_executor.execute_finish(
                ir,
                input_video=in_vid_path,
                voice_report=v_rep,
                out_dir=out_path,
                dry_run=dry_run,
            )
            return v_rep, f_rep

        s3_voice_report, s3_finish_report = guard.run_stage(
            "stage_3_voice_finish_plan",
            "native_voice_finish",
            _run_stage_3,
        )

        all_reports = [s0_report, s1_report, s2_report, s3_voice_report, s3_finish_report]
        render_status, pixels_rendered = summarize_stage_render_status(all_reports)
        in_process_dit_available = s2_report.status == "executed_in_process"

        plan_extras = build_native_plan_extras(
            ir,
            render_status=render_status,
            native_llm_load_error=stage0_state["load_error"],
        )
        plan_extras["pixels_rendered"] = pixels_rendered
        plan_extras["in_process_dit_available"] = in_process_dit_available

        keyframe_plan = dict(s1_report.artifacts.get("keyframe_plan") or s1_report.artifacts)
        s2_art = s2_report.artifacts
        voice_finish_plan: dict[str, Any] = {
            **dict(s3_voice_report.artifacts.get("voice_plan") or {}),
            **dict(s3_finish_report.artifacts.get("finish_plan") or {}),
            "cadence_target": dict(
                (s3_finish_report.artifacts.get("finish_plan") or {}).get("cadence_target")
                or {"mode": "on-2s", "target_eff_dps_band": [EFF_DPS_TARGET_BAND[0], EFF_DPS_TARGET_BAND[1]]}
            ),
        }

        story_critic = dict(ir.story_critic) if ir.story_critic is not None else {"passed": True}
        all_unloaded = all(rec.unloaded_cleanly for rec in guard.records)
        verified_pass = bool(ir_val["valid"]) and bool(story_critic.get("passed", True)) and all_unloaded

        result: dict[str, Any] = {
            "schema_version": "1.1",
            "execution_mode": "native_in_process",
            "external_daemons_called": 0,
            "dry_run": bool(dry_run),
            "max_rewrites": int(max_rewrites),
            "policy": self.policy.to_dict(),
            "native_writer_kind": stage0_state["writer_kind"],
            "selected_backend": backend_spec.to_dict(),
            "stages": [r.to_dict() for r in guard.records],
            "stage_reports": {r.stage_id: r.to_dict() for r in all_reports},
            "story_critic": story_critic,
            "director_ir": ir.to_dict(),
            "ir_validation": ir_val,
            "keyframe_plan": keyframe_plan,
            "layer_stream_plan": s2_art.get("layer_stream_plan") or {},
            "prefix_mask_plan": s2_art.get("prefix_mask_plan") or [],
            "rope_phase_plan": s2_art.get("rope_phase_plan") or [],
            "mosaic_cache_plan": s2_art.get("mosaic_cache_plan") or [],
            "voice_finish_plan": voice_finish_plan,
            "native_cuda_kernels": s2_art.get("native_cuda_kernels") or {},
            **plan_extras,
            "verified_pass": verified_pass,
        }
        # Guarantee strict RFC-8259 JSON serializability before returning.
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        return result

    @staticmethod
    def evaluate_multishot_release_gates(
        *,
        blocks: Sequence[Any] = (),
        init_image_paths: Sequence[Any] = (),
        shot_frames_or_paths: Sequence[Any] = (),
        forbidden_asset_sha256s: Sequence[str] | frozenset[str] = (),
        line_wavs_with_sr: Sequence[tuple[Any, int]] = (),
        line_texts: Sequence[str] = (),
        expected_emotions: Sequence[str] = (),
        lip_audit_items: Sequence[dict[str, Any]] = (),
        allow_unanchored_t2v: bool = False,
        require_arc_contrast: bool = True,
        shot_prompts: Sequence[str] | None = None,
        prompt_cache_keys: Sequence[str] | None = None,
        face_stiffness_audits: Sequence[Mapping[str, Any]] | None = None,
        coherence_audit: Mapping[str, Any] | None = None,
        require_wave_l_gates: bool = False,
    ) -> dict[str, Any]:
        """Run Wave K release gates and optional Wave L talking/consistency gates.

        Returns strict JSON-serializable report covering multi-shot I2V anchor discipline,
        recycled-asset/style freshness, dramatic-arc vocal contrast, speaking lip activity,
        and (when supplied or required) distinct shot prompts, face stiffness, and coherence.
        """
        from koma_h3.audio_acting.acting_dynamics import audit_dramatic_arc_contrast
        from koma_h3.critic.lip_and_freshness_audit import (
            audit_cross_shot_style_and_freshness,
            audit_talking_lip_activity,
        )
        from koma_h3.wish_brain.shot_director import validate_multishot_i2v_anchor_policy

        def _extract_defects(rep: Mapping[str, Any]) -> list[str]:
            tags: list[str] = []
            for key in ("defect_codes", "defects"):
                raw = rep.get(key)
                if raw is None or isinstance(raw, (str, bytes)):
                    continue
                for code in raw:
                    s = str(code)
                    if s and s not in tags:
                        tags.append(s)
            return tags

        anchor_rep = validate_multishot_i2v_anchor_policy(
            blocks,
            init_image_paths,
            allow_unanchored_t2v=allow_unanchored_t2v,
        )
        freshness_rep = (
            audit_cross_shot_style_and_freshness(
                shot_frames_or_paths,
                forbidden_asset_sha256s=forbidden_asset_sha256s,
            )
            if shot_frames_or_paths
            else {"passed": True, "defect_codes": [], "skipped": True}
        )
        arc_rep = (
            audit_dramatic_arc_contrast(
                line_wavs_with_sr,
                line_texts,
                expected_emotions=expected_emotions,
                require_arc_contrast=require_arc_contrast,
            )
            if line_wavs_with_sr
            else {"passed": True, "defect_codes": [], "skipped": True}
        )
        lip_reps: list[dict[str, Any]] = []
        for item in lip_audit_items:
            lip_reps.append(
                {
                    "shot_id": str(item.get("shot_id") or ""),
                    **audit_talking_lip_activity(
                        item["frames"],
                        item["audio_samples"],
                        int(item["sr"]),
                        mouth_roi=item["mouth_roi"],
                        fps=float(item.get("fps", 24.0)),
                        visible_speaking_face=bool(item.get("visible_speaking_face", True)),
                    ),
                }
            )
        lip_all_pass = all(bool(r.get("passed", False)) for r in lip_reps) if lip_reps else True

        # Optional Wave L gates: lazy import keeps Wave K callers completely decoupled.
        if shot_prompts is not None:
            prompts_list = list(shot_prompts)
            if prompts_list:
                from koma_h3.critic.lip_and_freshness_audit import audit_distinct_shot_prompts

                shot_ids: list[str] | None = None
                if blocks:
                    extracted_ids = [
                        str(
                            getattr(b, "block_id", None)
                            or (b.get("block_id") if isinstance(b, Mapping) else "")
                            or f"shot_{i}"
                        )
                        for i, b in enumerate(blocks)
                    ]
                    if len(extracted_ids) == len(prompts_list):
                        shot_ids = extracted_ids
                prompt_rep: dict[str, Any] = dict(
                    audit_distinct_shot_prompts(
                        prompts_list,
                        prompt_cache_keys=prompt_cache_keys,
                        shot_ids=shot_ids,
                    )
                )
            elif require_wave_l_gates:
                prompt_rep = {
                    "passed": False,
                    "defects": ["missing_distinct_shot_prompts_audit"],
                    "duplicate_prompt_pairs": [],
                    "duplicate_cache_key_pairs": [],
                    "skipped": False,
                }
            else:
                prompt_rep = {
                    "passed": True,
                    "defects": [],
                    "duplicate_prompt_pairs": [],
                    "duplicate_cache_key_pairs": [],
                    "skipped": True,
                }
        elif require_wave_l_gates:
            prompt_rep = {
                "passed": False,
                "defects": ["missing_distinct_shot_prompts_audit"],
                "duplicate_prompt_pairs": [],
                "duplicate_cache_key_pairs": [],
                "skipped": False,
            }
        else:
            prompt_rep = {
                "passed": True,
                "defects": [],
                "duplicate_prompt_pairs": [],
                "duplicate_cache_key_pairs": [],
                "skipped": True,
            }

        stiffness_reps: list[dict[str, Any]] = [dict(r) for r in (face_stiffness_audits or ())]
        if stiffness_reps:
            stiffness_all_pass = all(bool(r.get("passed", False)) for r in stiffness_reps)
            stiffness_missing_defects: list[str] = []
        elif require_wave_l_gates:
            stiffness_all_pass = False
            stiffness_missing_defects = ["missing_face_stiffness_audit"]
        else:
            stiffness_all_pass = True
            stiffness_missing_defects = []

        if coherence_audit is not None:
            coherence_rep: dict[str, Any] = dict(coherence_audit)
        elif require_wave_l_gates:
            coherence_rep = {
                "passed": False,
                "defects": ["missing_coherence_audit"],
                "skipped": False,
            }
        else:
            coherence_rep = {
                "passed": True,
                "defects": [],
                "skipped": True,
            }

        defect_codes: list[str] = []
        for rep in (anchor_rep, freshness_rep, arc_rep, *lip_reps, prompt_rep, *stiffness_reps, coherence_rep):
            for code in _extract_defects(rep):
                if code not in defect_codes:
                    defect_codes.append(code)
        for code in stiffness_missing_defects:
            if code not in defect_codes:
                defect_codes.append(code)

        out = {
            "passed": bool(
                anchor_rep.get("passed", False)
                and freshness_rep.get("passed", False)
                and arc_rep.get("passed", False)
                and lip_all_pass
                and prompt_rep.get("passed", False)
                and stiffness_all_pass
                and coherence_rep.get("passed", False)
            ),
            "defect_codes": defect_codes,
            "anchor_policy": anchor_rep,
            "style_and_freshness": freshness_rep,
            "dramatic_arc_contrast": arc_rep,
            "lip_activity": lip_reps,
            "distinct_shot_prompts": prompt_rep,
            "face_stiffness_audits": stiffness_reps,
            "coherence_audit": coherence_rep,
        }
        json.dumps(out, ensure_ascii=False, allow_nan=False)
        return out


__all__ = [
    "NativeFilmEngine",
]
