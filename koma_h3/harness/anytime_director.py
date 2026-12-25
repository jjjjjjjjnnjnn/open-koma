# SPDX-License-Identifier: Apache-2.0
"""Anytime Director orchestrating KOMA-H3 wish-to-hero autonomous loops.

Flow:
  Self-Research -> K=5 Divergent Blackboard -> Directorial IR ->
  RepairBlackboardDAG / BoundedRepairExecutor / Critic Gates -> Hero Package

Zero heavy top-level imports; supports dry_run=True deterministic CPU simulation
and pluggable renderer_fn callbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from koma_h3.contracts_types import (
    ClipCriticProtocol,
    MasterClock,
    RepairRouterProtocol,
    SeedPrunerProtocol,
    StyleContract,
)
from koma_h3.core.paths import resolve_studio_root
from koma_h3.harness._director_adapters import (
    ConformalPrunerAdapter,
    CriticGatesAdapter,
    SurgicalRepairAdapter,
    UCB1DirectionSelector,
    record_reflection_delta_credit,
)
from koma_h3.harness._director_loop import BlockExecutionTrace, run_repair_dag_block_loop
from koma_h3.harness._director_render import (
    RendererCallback,
    collect_native_missing_dependencies,
    make_live_runtime_renderer,
    resolve_video_backend,
    simulated_dry_run_render,
    write_json_strict,
)
from koma_h3.runtime.native_engine import RENDER_STATUS_PLAN_ONLY, RENDER_STATUS_REQUIRES_RENDERER, NativeFilmEngine
from koma_h3.runtime.native_llm import NativeLocalCreativeWriter
from koma_h3.runtime.native_vram_stage import ExternalServiceForbiddenError
from koma_h3.wish_brain.cast_world_vault import CastWorldVault
from koma_h3.wish_brain._concept_engine import DivergentSelectionResult, generate_divergent_concepts
from koma_h3.wish_brain._director_ir_compiler import compile_director_ir
from koma_h3.wish_brain._director_ir_dialects import validate_director_ir
from koma_h3.wish_brain._director_ir_types import DirectorIR, NarrativeBlock
from koma_h3.wish_brain._intent_parser_core import parse_wish
from koma_h3.wish_brain._intent_spec import WishSpec
from koma_h3.wish_brain.self_researcher import ResearchPrimitive, SelfResearcher
from koma_h3.wish_brain._story_room_llm import (
    OpenAICompatibleCreativeWriter,
    discover_local_creative_endpoint,
    select_creative_model,
)
from koma_h3.wish_brain._story_room_offline import DeterministicCreativeWriter
from koma_h3.memory.world_ledger import WorldStateLedger

STUDIO_ROOT = resolve_studio_root()


@dataclass(frozen=True)
class AnytimeDirectorResult:
    """Complete verified hero package + rejected trace emitted by AnytimeDirector."""

    run_id: str
    dry_run: bool
    autonomous: bool
    verified_pass: bool
    wish_spec: WishSpec
    research_primitives: tuple[ResearchPrimitive, ...]
    divergent: DivergentSelectionResult
    director_ir: DirectorIR
    ir_validation: dict[str, Any]
    block_traces: tuple[BlockExecutionTrace, ...]
    rejected_trace: tuple[dict[str, Any], ...]
    sibling_backends: dict[str, str] = field(default_factory=dict)
    hero_package_path: str = ""
    selected_backend: dict[str, Any] = field(default_factory=dict)
    execution_mode: str = "native_in_process"
    external_daemons_called: int = 0
    native_writer_kind: str = ""
    native_engine_plan: dict[str, Any] = field(default_factory=dict)
    repair_dag_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "dry_run": self.dry_run,
            "autonomous": self.autonomous,
            "verified_pass": self.verified_pass,
            "execution_mode": self.execution_mode,
            "external_daemons_called": self.external_daemons_called,
            "native_writer_kind": self.native_writer_kind,
            "native_engine_plan": dict(self.native_engine_plan),
            "repair_dag_summary": dict(self.repair_dag_summary),
            "wish_spec": self.wish_spec.to_dict(),
            "research_primitives": [p.to_dict() for p in self.research_primitives],
            "divergent_selection": self.divergent.to_dict(),
            "director_ir": self.director_ir.to_dict(),
            "ir_validation": dict(self.ir_validation),
            "block_traces": [bt.to_dict() for bt in self.block_traces],
            "rejected_trace": list(self.rejected_trace),
            "sibling_backends": dict(self.sibling_backends),
            "selected_backend": dict(self.selected_backend),
            "hero_package_path": self.hero_package_path,
        }


def _redact_home_path(text: str) -> str:
    try:
        home_str = str(Path.home())
        if home_str:
            text = text.replace(home_str, "<USER_HOME>")
            home_posix = home_str.replace("\\", "/")
            if home_posix != home_str:
                text = text.replace(home_posix, "<USER_HOME>")
    except OSError:
        return text
    return text


def _normalize_execution_mode(raw: str) -> str:
    eff = str(raw or "native").strip().lower()
    if eff in ("native", "native_in_process"):
        return "native_in_process"
    if eff in ("plan-only", "plan_only"):
        return "plan_only"
    if eff == "external_legacy":
        return "external_legacy"
    raise ValueError(f"Unsupported execution_mode {raw!r}; expected 'native', 'plan-only', or 'external_legacy'")


class AnytimeDirector:
    """End-to-end KOMA-H3 wish-to-hero autonomous director."""

    def __init__(
        self,
        *,
        studio_root: Path | str | None = None,
        vault: CastWorldVault | None = None,
        intel_dir: Path | str | None = None,
        engram_vault: Any | None = None,
        rules_path: Path | str | None = None,
        pruner: SeedPrunerProtocol | None = None,
        critic: ClipCriticProtocol | None = None,
        repair_router: RepairRouterProtocol | None = None,
        world_ledger: WorldStateLedger | None = None,
        master_clock: MasterClock | None = None,
        style_contract: StyleContract | None = None,
    ) -> None:
        self.studio_root = Path(studio_root) if studio_root is not None else STUDIO_ROOT
        self.vault = vault if vault is not None else CastWorldVault(seed_defaults=True)
        self.researcher = SelfResearcher(
            intel_dir=intel_dir if intel_dir is not None else (self.studio_root / "intel"),
            engram_vault=engram_vault,
        )
        self.rules_path = rules_path
        self._pruner: SeedPrunerProtocol = pruner if pruner is not None else ConformalPrunerAdapter()
        self._critic: ClipCriticProtocol = critic if critic is not None else CriticGatesAdapter()
        self._repair_router: RepairRouterProtocol = repair_router if repair_router is not None else SurgicalRepairAdapter()
        self._default_world_ledger = world_ledger
        self._default_master_clock = master_clock
        self._default_style_contract = style_contract

    def _select_writer(
        self,
        *,
        eff_execution_mode: str,
        writer: Any | None,
        eff_ext_url: str | None,
        creative_llm_model: str | None,
        offline_story: bool,
        native_llm_gguf: Path | str | None,
        allow_external_daemon: bool,
        dry_run: bool = False,
    ) -> tuple[Any, int]:
        if eff_execution_mode in ("native_in_process", "plan_only") and eff_ext_url and not allow_external_daemon:
            raise ExternalServiceForbiddenError(
                f"External creative LLM URL {eff_ext_url!r} is forbidden in {eff_execution_mode} mode; "
                "use execution_mode='external_legacy' with allow_external_daemon=True."
            )
        if writer is not None:
            return writer, 0
        use_external = (
            eff_execution_mode == "external_legacy" and (allow_external_daemon or bool(eff_ext_url))
        ) or (bool(eff_ext_url) and allow_external_daemon)
        if use_external:
            discovered = discover_local_creative_endpoint(
                explicit_url=eff_ext_url,
                offline_only=bool(offline_story and not eff_ext_url),
                allow_external_daemon=True,
            )
            if discovered is not None:
                base_url, model_ids = discovered
                chosen_model = creative_llm_model or select_creative_model(model_ids)
                if chosen_model:
                    return OpenAICompatibleCreativeWriter(base_url=base_url, model=chosen_model), 1
            return DeterministicCreativeWriter(), 0
        if eff_execution_mode == "plan_only" or ((offline_story or dry_run) and native_llm_gguf is None):
            return DeterministicCreativeWriter(), 0
        return NativeLocalCreativeWriter(gguf_path=native_llm_gguf), 0

    def _run_live_native(
        self,
        *,
        spec: WishSpec,
        director_ir: DirectorIR,
        backend_spec: Any,
        work_dir: Path,
        native_llm_gguf: Path | str | None,
        external_daemons_called: int,
        eff_writer: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
        if backend_spec.status == "planned_stub":
            notes = [str(n) for n in (backend_spec.runtime_metadata.get("notes") or ())]
            native_live_result: dict[str, Any] = {
                "render_status": "blocked_dependency", "pixels_rendered": False,
                "in_process_dit_available": False, "verified_pass": False, "stage_reports": {},
                "missing_dependencies": [f"backend_planned_stub:{backend_spec.backend_id}"], "notes": notes,
            }
            runtime_info = {"runtime_renderer": f"blocked_planned_stub:{backend_spec.backend_id}"}
        else:
            try:
                live_engine = NativeFilmEngine(enable_native_keyframe=True, enable_native_diffusion=True)
                native_live_result = live_engine.run_wish_native(
                    spec.raw_wish, resolution=director_ir.resolution, backend=backend_spec.backend_id,
                    apache_only=spec.apache_only, gguf_path=native_llm_gguf, dry_run=False,
                    out_dir=work_dir, offline_story=(external_daemons_called == 0),
                )
            except (OSError, ModuleNotFoundError, ImportError) as exc:
                native_live_result = {
                    "render_status": "blocked_dependency", "pixels_rendered": False,
                    "in_process_dit_available": False, "verified_pass": False, "stage_reports": {},
                    "missing_dependencies": [_redact_home_path(f"{type(exc).__name__}: {exc}")],
                }
            runtime_info = {"runtime_renderer": "koma_h3.runtime.native_engine.NativeFilmEngine.run_wish_native"}

        missing_deps = list(native_live_result.get("missing_dependencies") or ())
        if not missing_deps and not bool(native_live_result.get("pixels_rendered", False)):
            missing_deps = collect_native_missing_dependencies(native_live_result)
        elif native_live_result.get("stage_reports"):
            for item in collect_native_missing_dependencies(native_live_result):
                if item not in missing_deps:
                    missing_deps.append(item)

        pixels_rendered = bool(native_live_result.get("pixels_rendered", False))
        raw_status = str(native_live_result.get("render_status") or "blocked_dependency")
        plan = {
            "render_status": raw_status if pixels_rendered and raw_status == "rendered_full" else "blocked_dependency",
            "pixels_rendered": pixels_rendered,
            "in_process_dit_available": bool(native_live_result.get("in_process_dit_available", False)),
            "native_llm_load_error": str(native_live_result.get("native_llm_load_error") or getattr(eff_writer, "last_load_error", "") or ""),
            "risk_segment_first_idx": native_live_result.get("risk_segment_first_idx"),
            "packaging_audit": dict(native_live_result.get("packaging_audit") or {}),
            "stage_reports": dict(native_live_result.get("stage_reports") or {}),
            "missing_dependencies": missing_deps,
            "native_engine_routed": True, "native_keyframe_enabled": True, "native_diffusion_enabled": True,
            "notes": list(native_live_result.get("notes") or ()), "dry_run": False,
        }
        return native_live_result, plan, runtime_info

    def direct(
        self,
        wish: str,
        *,
        style: str = "auto", aspect: str = "auto", duration_s: str | float | int | None = "auto",
        quality: str = "auto", voice: str = "auto", platform: str = "auto",
        cast: str | Sequence[str] | None = "auto", resolution: str = "auto", upscaler: str = "auto",
        steps: str | int | None = None, blocks: int | None = None, use_frame0_guide: bool = True,
        backend: str = "auto", apache_only: bool = False, dry_run: bool = True, autonomous: bool = False,
        seed: int = 42, max_attempts_per_block: int = 3, out_dir: Path | str | None = None,
        renderer_fn: RendererCallback | None = None, world_ledger: WorldStateLedger | None = None,
        master_clock: MasterClock | None = None, style_contract: StyleContract | None = None,
        creative_llm_url: str | None = None, creative_llm_model: str | None = None,
        offline_story: bool = True, writer: Any | None = None, execution_mode: str = "native",
        native_llm_gguf: Path | str | None = None, external_llm_url: str | None = None,
        allow_external_daemon: bool = False,
    ) -> AnytimeDirectorResult:
        """Execute full Wish -> Research -> K=5 Divergent -> IR -> Repair DAG -> Hero Package."""
        spec = parse_wish(
            wish, style=style, aspect=aspect, duration_s=duration_s, quality=quality, voice=voice,
            platform=platform, cast=cast, resolution=resolution, upscaler=upscaler, steps=steps,
            block_count_override=blocks, backend=backend, apache_only=apache_only, rules_path=self.rules_path,
        )
        backend_spec = resolve_video_backend(backend=spec.backend, vram_gb=8.0, apache_only=spec.apache_only)
        selected_backend = backend_spec.to_dict()
        eff_ledger = world_ledger if world_ledger is not None else (self._default_world_ledger if self._default_world_ledger is not None else WorldStateLedger(vault=self.vault))
        eff_mode = _normalize_execution_mode(execution_mode)
        eff_writer, external_daemons_called = self._select_writer(
            eff_execution_mode=eff_mode, writer=writer, eff_ext_url=(external_llm_url or creative_llm_url),
            creative_llm_model=creative_llm_model, offline_story=offline_story,
            native_llm_gguf=native_llm_gguf, allow_external_daemon=allow_external_daemon,
            dry_run=dry_run,
        )
        native_writer_kind = str(getattr(eff_writer, "writer_kind", type(eff_writer).__name__))
        cast_anchors = eff_ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
        primitives = tuple(self.researcher.research(spec.raw_wish, intent_flags=spec.intent_flags, top_k=6))
        divergent = generate_divergent_concepts(spec, research_primitives=primitives, k=5)
        director_ir = compile_director_ir(
            spec, divergent.winner, cast_anchors=cast_anchors, strict_anti_ai=True,
            temporal_grid=backend_spec.temporal_grid(),
            master_clock=(master_clock if master_clock is not None else self._default_master_clock),
            style_contract=(style_contract if style_contract is not None else self._default_style_contract),
            world_ledger=eff_ledger, writer=eff_writer, offline_story=(external_daemons_called == 0),
        )
        ir_val = validate_director_ir(director_ir)

        native_engine_plan: dict[str, Any] = {}
        native_live_result: dict[str, Any] | None = None
        route_live_native = eff_mode == "native_in_process" and not dry_run and renderer_fn is None
        runtime_info: dict[str, str] = {}
        if eff_mode == "plan_only" or (eff_mode == "native_in_process" and not route_live_native):
            st_tag = RENDER_STATUS_PLAN_ONLY if (eff_mode == "plan_only" or dry_run) else RENDER_STATUS_REQUIRES_RENDERER
            native_engine_plan = NativeFilmEngine().plan_existing_ir(
                director_ir, dry_run=(eff_mode == "plan_only" or dry_run), render_status=st_tag,
                native_llm_load_error=str(getattr(eff_writer, "last_load_error", "") or ""),
            )
            native_engine_plan["missing_dependencies"] = []
            native_engine_plan["native_engine_routed"] = False
        elif route_live_native:
            work_dir = Path(out_dir) if out_dir is not None else (self.studio_root / "work" / "wish_live" / director_ir.ir_id)
            native_live_result, native_engine_plan, runtime_info = self._run_live_native(
                spec=spec, director_ir=director_ir, backend_spec=backend_spec, work_dir=work_dir,
                native_llm_gguf=native_llm_gguf, external_daemons_called=external_daemons_called, eff_writer=eff_writer,
            )

        rejected_trace: list[dict[str, Any]] = [
            {"stage": "concept_divergent", "treatment_id": r.treatment_id, "archetype": r.archetype,
             "reason": r.rejected_reason, "cliche_hits": list(r.cliche_hits),
             "total_score": round(r.score_breakdown.get("total", 0.0), 3)}
            for r in divergent.rejected_runner_ups
        ]
        repair_dag_summary: dict[str, Any] = {}
        if route_live_native and native_live_result is not None:
            pixels_ok = bool(native_engine_plan.get("pixels_rendered", False)) and native_engine_plan.get("render_status") == "rendered_full"
            native_ok = bool(native_live_result.get("verified_pass", False))
            all_blocks_passed = bool(ir_val["valid"]) and pixels_ok and native_ok
            err_summary = "; ".join(native_engine_plan.get("missing_dependencies") or ())
            traces = [
                BlockExecutionTrace(
                    block_id=b.block_id,
                    attempts=({"attempt": 0, "seed": int(seed) + b.index * 101, "status": "executed_in_process" if pixels_ok else "blocked_dependency",
                               "error": "" if pixels_ok else (err_summary or str(native_engine_plan.get("render_status"))),
                               "gate_pass": bool(pixels_ok and native_ok), "defect_codes": [] if pixels_ok else ["blocked_dependency"]},),
                    final_status="passed" if (pixels_ok and native_ok) else "failed",
                    final_seed=int(seed) + b.index * 101, repairs_applied=(),
                    final_metrics={"status": "executed_in_process" if pixels_ok else "blocked_dependency", "pixels_rendered": pixels_ok,
                                   "missing_dependencies": list(native_engine_plan.get("missing_dependencies") or ())},
                    final_route=dict(b.acting_route),
                )
                for b in director_ir.blocks
            ]
        else:
            render_cb = renderer_fn
            if render_cb is None:
                if eff_mode == "plan_only":
                    render_cb = lambda b, a, s, r, ra: {"status": RENDER_STATUS_PLAN_ONLY, "draft_score": 0.0, "intent_score": 0.0}
                    runtime_info = {"runtime_renderer": "plan_only"}
                elif dry_run:
                    render_cb = simulated_dry_run_render
                    runtime_info = {"runtime_renderer": "dry_run_simulator"}
                else:
                    work_dir = Path(out_dir) if out_dir is not None else (self.studio_root / "work" / "wish_live" / director_ir.ir_id)
                    render_cb, runtime_info = make_live_runtime_renderer(studio_root=self.studio_root, ir=director_ir, work_dir=work_dir, use_frame0_guide=use_frame0_guide, selected_backend=selected_backend)
                    if render_cb is None:
                        miss = [] if (self.studio_root / "config" / "h3_model_manifest.json").is_file() else ["config/h3_model_manifest.json"]
                        if runtime_info.get("runtime_renderer") == "unavailable":
                            miss.append("koma_h3.runtime.memory_orchestrator.render_wish_block")
                        err_msg = f"external_legacy missing: {', '.join(miss) or 'comfyui_port_8188'}"
                        render_cb = lambda b, a, s, r, ra, _e=err_msg: {"status": "blocked_dependency", "error": _e, "draft_score": 0.0, "intent_score": 0.0}
            traces, loop_ok, repair_dag_summary = run_repair_dag_block_loop(
                director_ir=director_ir, render_cb=render_cb, pruner=self._pruner, critic=self._critic,
                repair_router=self._repair_router, eff_execution_mode=eff_mode, seed=seed,
                max_attempts_per_block=max_attempts_per_block, rejected_trace=rejected_trace, world_ledger=eff_ledger,
            )
            all_blocks_passed = bool(ir_val["valid"]) and loop_ok

        run_sig = json.dumps({"ir": director_ir.ir_sha256, "dry_run": dry_run, "seed": seed, "autonomous": autonomous}, sort_keys=True, allow_nan=False)
        result = AnytimeDirectorResult(
            run_id=f"run_{hashlib.sha256(run_sig.encode('utf-8')).hexdigest()[:12]}",
            dry_run=dry_run, autonomous=autonomous, verified_pass=all_blocks_passed,
            wish_spec=spec, research_primitives=primitives, divergent=divergent, director_ir=director_ir,
            ir_validation=ir_val, block_traces=tuple(traces), rejected_trace=tuple(rejected_trace),
            sibling_backends={
                "blackboard": divergent.blackboard_backend,
                "conformal_pruner": str(getattr(self._pruner, "backend_name", type(self._pruner).__name__)),
                "pruner_calibration_status": str(getattr(self._pruner, "calibration_status", "external")),
                "critic_gates": str(getattr(self._critic, "backend_name", type(self._critic).__name__)),
                "surgical_repair": str(getattr(self._repair_router, "backend_name", type(self._repair_router).__name__)),
                "repair_dag": "koma_h3.harness.repair_dag",
                "video_backend": str(selected_backend.get("backend_id") or "minimax_h3"),
                "execution_mode": eff_mode, "native_writer_kind": native_writer_kind, **runtime_info,
            },
            selected_backend=selected_backend, hero_package_path="", execution_mode=eff_mode,
            external_daemons_called=external_daemons_called, native_writer_kind=native_writer_kind,
            native_engine_plan=native_engine_plan, repair_dag_summary=repair_dag_summary,
        )
        if out_dir is not None:
            target_dir = Path(out_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            hero_file = target_dir / "hero_package.json"
            write_json_strict(target_dir / "wish_spec.json", spec.to_dict())
            write_json_strict(target_dir / "director_ir.json", director_ir.to_dict())
            payload = result.to_dict()
            try:
                rel_hero = hero_file.resolve().relative_to(self.studio_root.resolve()).as_posix()
            except ValueError:
                rel_hero = hero_file.name
            payload["hero_package_path"] = rel_hero
            write_json_strict(hero_file, payload)
            result = AnytimeDirectorResult(**{**result.__dict__, "hero_package_path": rel_hero})
        return result


__all__ = [
    "AnytimeDirector", "AnytimeDirectorResult", "BlockExecutionTrace", "ConformalPrunerAdapter",
    "CriticGatesAdapter", "NarrativeBlock", "RendererCallback", "STUDIO_ROOT",
    "SurgicalRepairAdapter", "UCB1DirectionSelector", "record_reflection_delta_credit",
]
