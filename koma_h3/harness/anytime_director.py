"""Anytime Director orchestrating KOMA-H3 v3 wish-to-hero autonomous loops.

Flow:
  Self-Research -> K=5 Divergent Blackboard -> Directorial IR ->
  Draft / Conformal Pruner / Critic Gates / Surgical Repair -> Hero Package

Zero torch imports; supports dry_run=True deterministic CPU simulation and
pluggable renderer_fn callbacks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from koma_h3.audio_acting.acting_router import route_acting_audio
from koma_h3.contracts import (
    ClipCriticProtocol,
    MasterClock,
    OPTICS_DEFECT_CODES,
    RepairRouterProtocol,
    SeedPrunerProtocol,
    StyleContract,
)
from koma_h3.core.paths import find_ffmpeg, probe_cuda_runtime, resolve_studio_root
from koma_h3.critic.critic_gates import evaluate_block_gates
from koma_h3.critic.motion_qa import parse_freezedetect_log
from koma_h3.harness.conformal_seed_pruner import DualThresholdConformalPruner
from koma_h3.harness.surgical_repair import DEFECT_TO_REPAIR_ACTION, route_defect
from koma_h3.runtime.backend_registry import VideoBackendSpec, select_backend
from koma_h3.runtime.native_engine import (
    RENDER_STATUS_PLAN_ONLY,
    RENDER_STATUS_REQUIRES_RENDERER,
    NativeFilmEngine,
)
from koma_h3.runtime.native_llm import NativeLocalCreativeWriter
from koma_h3.runtime.native_vram_stage import ExternalServiceForbiddenError
from koma_h3.wish_brain.cast_world_vault import CastWorldVault
from koma_h3.wish_brain.concept_divergent import (
    DivergentSelectionResult,
    generate_divergent_concepts,
)
from koma_h3.wish_brain.director_ir import (
    DirectorIR,
    NarrativeBlock,
    compile_director_ir,
    validate_director_ir,
)
from koma_h3.wish_brain.intent_parser import WishSpec, parse_wish
from koma_h3.wish_brain.self_researcher import ResearchPrimitive, SelfResearcher
from koma_h3.wish_brain.story_room import (
    DeterministicCreativeWriter,
    OpenAICompatibleCreativeWriter,
    discover_local_creative_endpoint,
    select_creative_model,
)
from koma_h3.wish_brain.world_state_ledger import WorldStateLedger

STUDIO_ROOT = resolve_studio_root()

RendererCallback = Callable[[NarrativeBlock, int, int, dict[str, Any], str | None], dict[str, Any]]

_LEGACY_DEFECT_ALIASES: dict[str, str] = {
    "audio_flat_monotone": "audio_flat_or_lip_drift",
    "silent_mouth_twitch": "audio_flat_or_lip_drift",
}


@dataclass(frozen=True)
class BlockExecutionTrace:
    """Per-block draft, pruning, critic, and surgical repair execution trace."""

    block_id: str
    attempts: tuple[dict[str, Any], ...]
    final_status: str  # "passed" | "failed"
    final_seed: int
    repairs_applied: tuple[str, ...]
    final_metrics: dict[str, Any]
    final_route: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "attempts": list(self.attempts),
            "final_status": self.final_status,
            "final_seed": self.final_seed,
            "repairs_applied": list(self.repairs_applied),
            "final_metrics": dict(self.final_metrics),
            "final_route": dict(self.final_route),
        }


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


class ConformalPrunerAdapter:
    """Typed SeedPrunerProtocol adapter around DualThresholdConformalPruner."""

    backend_name: str = "koma_h3.harness.conformal_seed_pruner"

    def __init__(self, pruner: DualThresholdConformalPruner | None = None) -> None:
        if pruner is not None:
            self._pruner = pruner
        else:
            # Nonconformity/loss scores (lower is better): good <= 0.24, bad >= 0.50.
            self._pruner = DualThresholdConformalPruner.from_calibration(
                good_scores=[0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24],
                bad_scores=[0.50, 0.54, 0.58, 0.62, 0.66, 0.70, 0.74, 0.78, 0.82, 0.86],
                alpha_accept=0.10,
                alpha_abort=0.10,
            )

    def decide_step(self, score: float, step_k: int, max_k: int) -> str:
        loss_score = max(0.0, min(1.0, 1.0 - float(score)))
        return self._pruner.decide_step(loss_score, step_k, max_k)


class CriticGatesAdapter:
    """Typed ClipCriticProtocol adapter around evaluate_block_gates."""

    backend_name: str = "koma_h3.critic.critic_gates"

    def evaluate(
        self,
        block_id: str,
        metrics: Mapping[str, Any],
        *,
        border_luma_ceiling: float = 215.0,
    ) -> tuple[bool, list[str]]:
        norm_metrics = _normalize_critic_metrics(metrics)
        res = evaluate_block_gates(
            norm_metrics,
            thresholds={
                "max_border_luma_255": border_luma_ceiling,
                "max_mean_luma_255": border_luma_ceiling,
            },
            block_id=block_id,
        )
        defects_raw = res.get("defects") or []
        codes = [
            str(d["defect_code"]) if isinstance(d, Mapping) else str(d.defect_code)
            for d in defects_raw
        ]
        return bool(res["overall_pass"]), list(dict.fromkeys(codes))


class SurgicalRepairAdapter:
    """Typed RepairRouterProtocol adapter around surgical_repair.route_defect."""

    backend_name: str = "koma_h3.harness.surgical_repair"

    def route(self, defect_code: str, *, block_id: str | None = None) -> str:
        canonical = _LEGACY_DEFECT_ALIASES.get(defect_code, defect_code)
        if canonical in OPTICS_DEFECT_CODES:
            return "rerender_camera_rig"
        if canonical not in DEFECT_TO_REPAIR_ACTION:
            canonical = "local_visual_defect"
        directive = route_defect(canonical, block_id=block_id)
        return directive.action


def _normalize_critic_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    norm = dict(metrics)
    if "border_luma_255" not in norm and "border_luma_max" in norm:
        norm["border_luma_255"] = norm["border_luma_max"]
    if "abs_lag_ms" not in norm and "abs_lip_lag_ms" in norm:
        norm["abs_lag_ms"] = norm["abs_lip_lag_ms"]
    if "mirrored_clip" not in norm and "mirrored_clip_flag" in norm:
        norm["mirrored_clip"] = norm["mirrored_clip_flag"]
    if "seam_luma_delta_255" not in norm and "seam_luma_delta" in norm:
        norm["seam_luma_delta_255"] = norm["seam_luma_delta"]
    return norm


def _simulated_dry_run_render(
    block: NarrativeBlock,
    attempt: int,
    seed: int,
    route: dict[str, Any],
    repair_action: str | None,
) -> dict[str, Any]:
    """Deterministic CPU-only simulation exercising surgical repair on block_02 attempt 0."""
    _ = (seed, route)
    if block.index == 1 and attempt == 0 and repair_action is None:
        # Inject one deterministic acoustic flatness defect so the dry-run proves surgical repair!
        return {
            "draft_score": 0.61,
            "border_luma_255": 182.0,
            "frozen_ratio": 0.14,
            "f0_pitch_iqr_st": 0.35,
            "abs_lag_ms": 58.0,
            "silent_mouth_twitch_score": 0.08,
            "clip_ratio": 0.0,
            "mirrored_clip": False,
            "seam_luma_delta_255": 6.5,
            "intent_score": 91.0,
            "simulated_note": "injected_flat_prosody_and_lip_drift",
        }
    return {
        "draft_score": 0.89 if repair_action else 0.86,
        "border_luma_255": 176.0,
        "frozen_ratio": 0.12,
        "f0_pitch_iqr_st": 2.45 if repair_action == "add_guide_acting_audio_reinject" else 2.15,
        "abs_lag_ms": 14.0 if repair_action == "add_guide_acting_audio_reinject" else 18.0,
        "silent_mouth_twitch_score": 0.02,
        "clip_ratio": 0.0,
        "mirrored_clip": False,
        "seam_luma_delta_255": 5.2,
        "intent_score": 93.0,
        "simulated_note": "repaired_pass" if repair_action else "first_pass_clean",
    }


def _write_json_strict(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _collect_native_missing_dependencies(native_result: Mapping[str, Any]) -> list[str]:
    """Collect exact missing packages, weights, binaries, or GPU blockers from a native run."""
    missing: list[str] = []
    stage_reports = native_result.get("stage_reports")
    if isinstance(stage_reports, Mapping):
        for stage_id, rep in stage_reports.items():
            if not isinstance(rep, Mapping):
                continue
            if str(rep.get("status") or "") == "blocked_dependency":
                err = str(rep.get("error") or "blocked_dependency").strip()
                item = f"{stage_id}: {err}"
                if item not in missing:
                    missing.append(item)
    if find_ffmpeg() is None and "binary:ffmpeg" not in missing:
        missing.append("binary:ffmpeg")
    gpu = probe_cuda_runtime()
    if gpu.get("cuda_visible_devices_disabled"):
        if "env:CUDA_VISIBLE_DEVICES_disabled" not in missing:
            missing.append("env:CUDA_VISIBLE_DEVICES_disabled")
    elif not gpu.get("gpu_detected"):
        if "hardware:cuda_gpu_not_detected" not in missing:
            missing.append("hardware:cuda_gpu_not_detected")
    return missing


def _resolve_video_backend(
    backend: str = "auto",
    *,
    vram_gb: float = 8.0,
    apache_only: bool = False,
) -> VideoBackendSpec:
    """Resolve video backend spec via koma_h3.runtime.backend_registry (zero torch)."""
    return select_backend(backend=backend, vram_gb=vram_gb, apache_only=apache_only)


def _make_live_runtime_renderer(
    *,
    studio_root: Path,
    ir: DirectorIR,
    work_dir: Path,
    use_frame0_guide: bool = True,
    selected_backend: Mapping[str, Any] | None = None,
) -> tuple[RendererCallback | None, dict[str, str]]:
    """Build lazy koma_h3.runtime callback for dry_run=False (zero top-level torch).

    Exact cross-module contract with koma_h3.runtime:
    - koma_h3.runtime.memory_orchestrator.render_wish_block(
          block_spec, *, out_dir, manifest_path, steps, seed, use_frame0_guide, resolution
      ) -> dict
    - koma_h3.runtime.anime_cadence_engine.apply_anime_cadence(
          input_mp4, output_mp4, *, mode, target_eff_dps
      ) -> dict
    - koma_h3.runtime.upscale_4k.upscale_to_target(
          input_mp4, output_mp4, *, target_resolution, upscaler, manifest_path
      ) -> dict
    """
    info = {
        "runtime_renderer": "unavailable",
        "cadence_engine": "unavailable",
        "upscale_4k": "unavailable",
    }
    try:
        from koma_h3.runtime import memory_orchestrator as mo_mod  # type: ignore[import-not-found]
    except Exception:
        return None, info

    render_fn = getattr(mo_mod, "render_wish_block", None)
    if not callable(render_fn):
        return None, info
    info["runtime_renderer"] = "koma_h3.runtime.memory_orchestrator.render_wish_block"

    cadence_fn = None
    try:
        from koma_h3.runtime import anime_cadence_engine as ace_mod  # type: ignore[import-not-found]

        fn = getattr(ace_mod, "apply_anime_cadence", None)
        if callable(fn):
            cadence_fn = fn
            info["cadence_engine"] = "koma_h3.runtime.anime_cadence_engine.apply_anime_cadence"
    except (ImportError, ModuleNotFoundError):
        pass

    upscale_fn = None
    try:
        from koma_h3.runtime import upscale_4k as up_mod  # type: ignore[import-not-found]

        fn = getattr(up_mod, "upscale_to_target", None)
        if callable(fn):
            upscale_fn = fn
            info["upscale_4k"] = "koma_h3.runtime.upscale_4k.upscale_to_target"
    except (ImportError, ModuleNotFoundError):
        pass

    manifest_path = studio_root / "config" / "h3_model_manifest.json"
    if not manifest_path.is_file():
        return None, info

    def _cb(
        block: NarrativeBlock,
        attempt: int,
        seed: int,
        route: dict[str, Any],
        repair_action: str | None,
    ) -> dict[str, Any]:
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
            return {
                "status": "runtime_unavailable",
                "error": "CUDA_VISIBLE_DEVICES=-1 forbids live GPU render",
                "draft_score": 0.0,
                "intent_score": 0.0,
            }
        block_out = work_dir / f"{block.block_id}_att{attempt}"
        block_out.mkdir(parents=True, exist_ok=True)
        frame0_flag = use_frame0_guide or repair_action == "enable_frame0_guide_lighting_lock"
        # Populate exact 1:1 keys consumed by koma_h3.runtime.memory_orchestrator.render_wish_block.
        rendered_prompt = block.prompt_sections.render()
        ref_audios = [block.ref_audio] if block.ref_audio else []
        block_spec = {
            **block.to_dict(),
            "h3_prompt": rendered_prompt,
            "prompt": rendered_prompt,
            "frames": block.frame_count,
            "ref_audios": ref_audios,
            "width": ir.width,
            "height": ir.height,
            "target_width": ir.target_width,
            "target_height": ir.target_height,
            "acting_route": route,
            "repair_action": repair_action,
            "steps": ir.steps,
            "upscaler": ir.upscaler,
            "backend_id": str((selected_backend or {}).get("backend_id") or "minimax_h3"),
            "apache_only": bool((selected_backend or {}).get("is_apache_only", False)),
        }
        try:
            res = dict(
                render_fn(
                    block_spec,
                    out_dir=block_out,
                    manifest_path=manifest_path,
                    steps=ir.steps,
                    seed=seed,
                    use_frame0_guide=frame0_flag,
                    resolution=ir.resolution,
                )
            )
        except Exception as exc:
            return {
                "status": "runtime_unavailable",
                "error": f"{type(exc).__name__}: {exc}",
                "draft_score": 0.0,
                "intent_score": 0.0,
            }

        if res.get("status") == "error":
            return {
                "status": "runtime_unavailable",
                "error": str(res.get("error") or "runtime_render_error"),
                "draft_score": 0.0,
                "intent_score": 0.0,
            }

        # Promote inner metrics dict emitted by render_wish_block so critic gates read real metrics.
        inner_metrics = res.get("metrics")
        if isinstance(inner_metrics, Mapping):
            for mk, mv in inner_metrics.items():
                res.setdefault(mk, mv)

        raw_mp4 = res.get("output_mp4") or res.get("video_path")
        if raw_mp4 and Path(str(raw_mp4)).is_file():
            cur_mp4 = Path(str(raw_mp4))
            if cadence_fn is not None:
                cad_mp4 = block_out / f"{block.block_id}_cadence.mp4"
                try:
                    cad_res = cadence_fn(cur_mp4, cad_mp4, mode=block.cadence, target_eff_dps=11.65)
                    res["cadence_result"] = dict(cad_res) if isinstance(cad_res, Mapping) else {"status": "ok"}
                    if cad_mp4.is_file():
                        cur_mp4 = cad_mp4
                except Exception as exc:
                    res["cadence_error"] = f"{type(exc).__name__}: {exc}"
            if upscale_fn is not None and ir.resolution in ("1080p", "4k"):
                up_mp4 = block_out / f"{block.block_id}_{ir.resolution}.mp4"
                try:
                    up_res = upscale_fn(
                        cur_mp4,
                        up_mp4,
                        target_resolution=ir.resolution,
                        upscaler=ir.upscaler,
                        manifest_path=manifest_path,
                    )
                    res["upscale_result"] = dict(up_res) if isinstance(up_res, Mapping) else {"status": "ok"}
                    if up_mp4.is_file():
                        res["final_mp4"] = str(up_mp4)
                except Exception as exc:
                    res["upscale_error"] = f"{type(exc).__name__}: {exc}"
        return res

    return _cb, info


class AnytimeDirector:
    """End-to-end KOMA-H3 v3 wish-to-hero autonomous director."""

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
        self._repair_router: RepairRouterProtocol = (
            repair_router if repair_router is not None else SurgicalRepairAdapter()
        )
        self._default_world_ledger = world_ledger
        self._default_master_clock = master_clock
        self._default_style_contract = style_contract

    def direct(
        self,
        wish: str,
        *,
        style: str = "auto",
        aspect: str = "auto",
        duration_s: str | float | int | None = "auto",
        quality: str = "auto",
        voice: str = "auto",
        platform: str = "auto",
        cast: str | Sequence[str] | None = "auto",
        resolution: str = "auto",
        upscaler: str = "auto",
        steps: str | int | None = None,
        blocks: int | None = None,
        use_frame0_guide: bool = True,
        backend: str = "auto",
        apache_only: bool = False,
        dry_run: bool = True,
        autonomous: bool = False,
        seed: int = 42,
        max_attempts_per_block: int = 3,
        out_dir: Path | str | None = None,
        renderer_fn: RendererCallback | None = None,
        world_ledger: WorldStateLedger | None = None,
        master_clock: MasterClock | None = None,
        style_contract: StyleContract | None = None,
        creative_llm_url: str | None = None,
        creative_llm_model: str | None = None,
        offline_story: bool = True,
        writer: Any | None = None,
        execution_mode: str = "native",
        native_llm_gguf: Path | str | None = None,
        external_llm_url: str | None = None,
        allow_external_daemon: bool = False,
    ) -> AnytimeDirectorResult:
        """Execute full Wish -> Research -> K=5 Divergent -> IR -> Loop -> Hero Package pipeline."""
        spec = parse_wish(
            wish,
            style=style,
            aspect=aspect,
            duration_s=duration_s,
            quality=quality,
            voice=voice,
            platform=platform,
            cast=cast,
            resolution=resolution,
            upscaler=upscaler,
            steps=steps,
            block_count_override=blocks,
            backend=backend,
            apache_only=apache_only,
            rules_path=self.rules_path,
        )
        backend_spec = _resolve_video_backend(
            backend=spec.backend,
            vram_gb=8.0,
            apache_only=spec.apache_only,
        )
        selected_backend = backend_spec.to_dict()
        temporal_grid = backend_spec.temporal_grid()
        eff_ledger = (
            world_ledger
            if world_ledger is not None
            else (
                self._default_world_ledger
                if self._default_world_ledger is not None
                else WorldStateLedger(vault=self.vault)
            )
        )
        eff_clock = master_clock if master_clock is not None else self._default_master_clock
        eff_style = style_contract if style_contract is not None else self._default_style_contract

        eff_mode_raw = str(execution_mode or "native").strip().lower()
        if eff_mode_raw in ("native", "native_in_process"):
            eff_execution_mode = "native_in_process"
        elif eff_mode_raw in ("plan-only", "plan_only"):
            eff_execution_mode = "plan_only"
        elif eff_mode_raw == "external_legacy":
            eff_execution_mode = "external_legacy"
        else:
            raise ValueError(
                f"Unsupported execution_mode {execution_mode!r}; expected 'native', 'plan-only', or 'external_legacy'"
            )

        eff_ext_url = external_llm_url or creative_llm_url
        if eff_execution_mode in ("native_in_process", "plan_only") and eff_ext_url and not allow_external_daemon:
            raise ExternalServiceForbiddenError(
                f"External creative LLM URL {eff_ext_url!r} is forbidden in {eff_execution_mode} mode; "
                "use execution_mode='external_legacy' with allow_external_daemon=True."
            )

        external_daemons_called = 0
        eff_writer = writer
        if eff_writer is None:
            use_external = (
                eff_execution_mode == "external_legacy"
                and (allow_external_daemon or bool(eff_ext_url))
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
                        eff_writer = OpenAICompatibleCreativeWriter(
                            base_url=base_url,
                            model=chosen_model,
                        )
                        external_daemons_called = 1
                if eff_writer is None:
                    eff_writer = DeterministicCreativeWriter()
            else:
                eff_writer = NativeLocalCreativeWriter(gguf_path=native_llm_gguf)

        native_writer_kind = str(getattr(eff_writer, "writer_kind", type(eff_writer).__name__))
        cast_anchors = eff_ledger.resolve_anchors(spec.cast_ids, include_worlds=True)
        primitives = tuple(self.researcher.research(spec.raw_wish, intent_flags=spec.intent_flags, top_k=6))
        divergent = generate_divergent_concepts(spec, research_primitives=primitives, k=5)
        director_ir = compile_director_ir(
            spec,
            divergent.winner,
            cast_anchors=cast_anchors,
            strict_anti_ai=True,
            temporal_grid=temporal_grid,
            master_clock=eff_clock,
            style_contract=eff_style,
            world_ledger=eff_ledger,
            writer=eff_writer,
            offline_story=(external_daemons_called == 0),
        )
        ir_val = validate_director_ir(director_ir)

        native_engine_plan: dict[str, Any] = {}
        native_live_result: dict[str, Any] | None = None
        route_live_native = (
            eff_execution_mode == "native_in_process" and not dry_run and renderer_fn is None
        )
        if eff_execution_mode == "plan_only":
            native_engine_plan = NativeFilmEngine().plan_existing_ir(
                director_ir,
                dry_run=True,
                render_status=RENDER_STATUS_PLAN_ONLY,
                native_llm_load_error=str(getattr(eff_writer, "last_load_error", "") or ""),
            )
            native_engine_plan["missing_dependencies"] = []
            native_engine_plan["native_engine_routed"] = False
        elif eff_execution_mode == "native_in_process" and not route_live_native:
            native_engine_plan = NativeFilmEngine().plan_existing_ir(
                director_ir,
                dry_run=dry_run,
                render_status=RENDER_STATUS_PLAN_ONLY if dry_run else RENDER_STATUS_REQUIRES_RENDERER,
                native_llm_load_error=str(getattr(eff_writer, "last_load_error", "") or ""),
            )
            native_engine_plan["missing_dependencies"] = []
            native_engine_plan["native_engine_routed"] = False

        pruner_backend = str(getattr(self._pruner, "backend_name", type(self._pruner).__name__))
        critic_backend_used = str(getattr(self._critic, "backend_name", type(self._critic).__name__))
        repair_backend_used = str(
            getattr(self._repair_router, "backend_name", type(self._repair_router).__name__)
        )
        runtime_info: dict[str, str] = {}

        if route_live_native:
            work_dir = Path(out_dir) if out_dir is not None else (self.studio_root / "work" / "wish_live" / director_ir.ir_id)
            if backend_spec.status == "planned_stub":
                notes = [str(n) for n in (backend_spec.runtime_metadata.get("notes") or ())]
                missing = [f"backend_planned_stub:{backend_spec.backend_id}"]
                native_live_result = {
                    "render_status": "blocked_dependency",
                    "pixels_rendered": False,
                    "in_process_dit_available": False,
                    "verified_pass": False,
                    "stage_reports": {},
                    "missing_dependencies": missing,
                    "notes": notes,
                }
                runtime_info = {"runtime_renderer": f"blocked_planned_stub:{backend_spec.backend_id}"}
            else:
                try:
                    live_engine = NativeFilmEngine(
                        enable_native_keyframe=True,
                        enable_native_diffusion=True,
                    )
                    native_live_result = live_engine.run_wish_native(
                        spec.raw_wish,
                        resolution=director_ir.resolution,
                        backend=backend_spec.backend_id,
                        apache_only=spec.apache_only,
                        gguf_path=native_llm_gguf,
                        dry_run=False,
                        out_dir=work_dir,
                        offline_story=(external_daemons_called == 0),
                    )
                except (OSError, ModuleNotFoundError, ImportError) as exc:
                    err_text = f"{type(exc).__name__}: {exc}"
                    try:
                        home_str = str(Path.home())
                        if home_str:
                            err_text = err_text.replace(home_str, "<USER_HOME>")
                            home_posix = home_str.replace("\\", "/")
                            if home_posix != home_str:
                                err_text = err_text.replace(home_posix, "<USER_HOME>")
                    except OSError:
                        pass
                    native_live_result = {
                        "render_status": "blocked_dependency",
                        "pixels_rendered": False,
                        "in_process_dit_available": False,
                        "verified_pass": False,
                        "stage_reports": {},
                        "missing_dependencies": [err_text],
                    }
                runtime_info = {"runtime_renderer": "koma_h3.runtime.native_engine.NativeFilmEngine.run_wish_native"}

            missing_deps = list(native_live_result.get("missing_dependencies") or ())
            if not missing_deps and not bool(native_live_result.get("pixels_rendered", False)):
                missing_deps = _collect_native_missing_dependencies(native_live_result)
            elif native_live_result.get("stage_reports"):
                for item in _collect_native_missing_dependencies(native_live_result):
                    if item not in missing_deps:
                        missing_deps.append(item)

            pixels_rendered = bool(native_live_result.get("pixels_rendered", False))
            raw_status = str(native_live_result.get("render_status") or "blocked_dependency")
            eff_render_status = (
                raw_status
                if pixels_rendered and raw_status == "rendered_full"
                else "blocked_dependency"
            )
            native_engine_plan = {
                "render_status": eff_render_status,
                "pixels_rendered": pixels_rendered,
                "in_process_dit_available": bool(native_live_result.get("in_process_dit_available", False)),
                "native_llm_load_error": str(
                    native_live_result.get("native_llm_load_error")
                    or getattr(eff_writer, "last_load_error", "")
                    or ""
                ),
                "risk_segment_first_idx": native_live_result.get("risk_segment_first_idx"),
                "packaging_audit": dict(native_live_result.get("packaging_audit") or {}),
                "stage_reports": dict(native_live_result.get("stage_reports") or {}),
                "missing_dependencies": missing_deps,
                "native_engine_routed": True,
                "native_keyframe_enabled": True,
                "native_diffusion_enabled": True,
                "notes": list(native_live_result.get("notes") or ()),
                "dry_run": False,
            }

        render_cb = renderer_fn
        if not route_live_native and render_cb is None:
            if eff_execution_mode == "plan_only":
                def _plan_only_cb(
                    block: NarrativeBlock,
                    attempt: int,
                    seed_val: int,
                    route: dict[str, Any],
                    repair_action: str | None,
                ) -> dict[str, Any]:
                    _ = (block, attempt, seed_val, route, repair_action)
                    return {
                        "status": RENDER_STATUS_PLAN_ONLY,
                        "draft_score": 0.0,
                        "intent_score": 0.0,
                    }
                render_cb = _plan_only_cb
                runtime_info = {"runtime_renderer": "plan_only"}
            elif dry_run:
                render_cb = _simulated_dry_run_render
                runtime_info = {"runtime_renderer": "dry_run_simulator"}
            else:
                work_dir = Path(out_dir) if out_dir is not None else (self.studio_root / "work" / "wish_live" / director_ir.ir_id)
                render_cb, runtime_info = _make_live_runtime_renderer(
                    studio_root=self.studio_root,
                    ir=director_ir,
                    work_dir=work_dir,
                    use_frame0_guide=use_frame0_guide,
                    selected_backend=selected_backend,
                )
                if render_cb is None:
                    missing_legacy: list[str] = []
                    if not (self.studio_root / "config" / "h3_model_manifest.json").is_file():
                        missing_legacy.append("config/h3_model_manifest.json")
                    if runtime_info.get("runtime_renderer") == "unavailable":
                        missing_legacy.append("koma_h3.runtime.memory_orchestrator.render_wish_block")
                    err_msg = f"external_legacy missing: {', '.join(missing_legacy) or 'comfyui_port_8188'}"

                    def _unavailable_cb(
                        block: NarrativeBlock,
                        attempt: int,
                        seed_val: int,
                        route: dict[str, Any],
                        repair_action: str | None,
                    ) -> dict[str, Any]:
                        _ = (block, attempt, seed_val, route, repair_action)
                        return {
                            "status": "blocked_dependency",
                            "error": err_msg,
                            "draft_score": 0.0,
                            "intent_score": 0.0,
                        }
                    render_cb = _unavailable_cb

        traces: list[BlockExecutionTrace] = []
        rejected_trace: list[dict[str, Any]] = [
            {
                "stage": "concept_divergent",
                "treatment_id": r.treatment_id,
                "archetype": r.archetype,
                "reason": r.rejected_reason,
                "cliche_hits": list(r.cliche_hits),
                "total_score": round(r.score_breakdown.get("total", 0.0), 3),
            }
            for r in divergent.rejected_runner_ups
        ]

        all_blocks_passed = bool(ir_val["valid"])
        if route_live_native and native_live_result is not None:
            pixels_ok = (
                bool(native_engine_plan.get("pixels_rendered", False))
                and native_engine_plan.get("render_status") == "rendered_full"
            )
            native_ok = bool(native_live_result.get("verified_pass", False))
            all_blocks_passed = bool(ir_val["valid"]) and pixels_ok and native_ok
            err_summary = "; ".join(native_engine_plan.get("missing_dependencies") or ())
            for block in director_ir.blocks:
                block_seed = int(seed) + block.index * 101
                attempt_status = "executed_in_process" if pixels_ok else "blocked_dependency"
                traces.append(
                    BlockExecutionTrace(
                        block_id=block.block_id,
                        attempts=({
                            "attempt": 0,
                            "seed": block_seed,
                            "status": attempt_status,
                            "error": "" if pixels_ok else (err_summary or str(native_engine_plan.get("render_status"))),
                            "gate_pass": bool(pixels_ok and native_ok),
                            "defect_codes": [] if pixels_ok else ["blocked_dependency"],
                        },),
                        final_status="passed" if (pixels_ok and native_ok) else "failed",
                        final_seed=block_seed,
                        repairs_applied=(),
                        final_metrics={
                            "status": attempt_status,
                            "pixels_rendered": pixels_ok,
                            "missing_dependencies": list(native_engine_plan.get("missing_dependencies") or ()),
                        },
                        final_route=dict(block.acting_route),
                    )
                )
        else:
            for block in director_ir.blocks:
                attempts: list[dict[str, Any]] = []
                repairs_applied: list[str] = []
                current_route = dict(block.acting_route)
                repair_action: str | None = None
                block_seed = int(seed) + block.index * 101
                passed = False
                last_metrics: dict[str, Any] = {}

                for att in range(max(1, int(max_attempts_per_block))):
                    assert render_cb is not None
                    metrics = dict(render_cb(block, att, block_seed, current_route, repair_action))
                    last_metrics = metrics
                    if metrics.get("status") == RENDER_STATUS_PLAN_ONLY:
                        attempts.append({
                            "attempt": att,
                            "seed": block_seed,
                            "status": RENDER_STATUS_PLAN_ONLY,
                            "gate_pass": True,
                            "defect_codes": [],
                        })
                        passed = True
                        break
                    if metrics.get("status") in ("runtime_unavailable", "blocked_dependency"):
                        status_tag = str(metrics.get("status"))
                        attempts.append({
                            "attempt": att,
                            "seed": block_seed,
                            "status": status_tag,
                            "error": str(metrics.get("error") or status_tag),
                            "gate_pass": False,
                            "defect_codes": [status_tag],
                        })
                        passed = False
                        break
                    draft_score = float(metrics.get("draft_score", 0.85))
                    prune_decision = self._pruner.decide_step(draft_score, att, max_attempts_per_block)
                    gate_ok, defect_codes = self._critic.evaluate(
                        block.block_id,
                        metrics,
                        border_luma_ceiling=director_ir.border_luma_ceiling,
                    )
                    if isinstance(metrics.get("freezedetect_log"), str):
                        fz = parse_freezedetect_log(
                            metrics["freezedetect_log"],
                            planned_holds=director_ir.planned_holds,
                        )
                        if not fz["passed"]:
                            gate_ok = False
                            for dc in fz["defect_codes"]:
                                if dc not in defect_codes:
                                    defect_codes.append(dc)

                    attempt_rec: dict[str, Any] = {
                        "attempt": att,
                        "seed": block_seed,
                        "repair_action_applied": repair_action,
                        "draft_score": round(draft_score, 4),
                        "prune_decision": prune_decision,
                        "gate_pass": gate_ok,
                        "defect_codes": defect_codes,
                        "acting_mode": current_route.get("mode"),
                        "acting_engine": current_route.get("engine"),
                    }

                    if gate_ok and prune_decision != "abort":
                        attempts.append(attempt_rec)
                        passed = True
                        break

                    # Surgical defect-to-repair routing (never blind random seed reroll!).
                    primary_defect = defect_codes[0] if defect_codes else "local_visual_defect"
                    next_repair = self._repair_router.route(primary_defect, block_id=block.block_id)
                    attempt_rec["routed_next_repair"] = next_repair
                    attempts.append(attempt_rec)
                    repairs_applied.append(next_repair)
                    rejected_trace.append({
                        "stage": "block_gate_repair",
                        "block_id": block.block_id,
                        "attempt": att,
                        "defect_codes": defect_codes,
                        "repair_action": next_repair,
                        "blind_seed_reroll": False,
                    })
                    repair_action = next_repair

                    # If defect is audio/lip related, escalate acting router using critic feedback!
                    if primary_defect in ("audio_flat_or_lip_drift", "audio_flat_monotone", "silent_mouth_twitch", "truncated_vo"):
                        escalated = route_acting_audio(
                            block.dialogue_zh,
                            speaker_id=block.speaker_id,
                            emotion=block.emotion,
                            acting_complexity=0.85,
                            voice_ref_wav=block.ref_audio,
                            voice_pref="auto",
                            critic_feedback=defect_codes,
                            duration_s=block.duration_s,
                        )
                        current_route = escalated.to_dict()

                if not passed:
                    all_blocks_passed = False

                final_status = (
                    RENDER_STATUS_PLAN_ONLY
                    if eff_execution_mode == "plan_only" and passed
                    else ("passed" if passed else "failed")
                )
                traces.append(
                    BlockExecutionTrace(
                        block_id=block.block_id,
                        attempts=tuple(attempts),
                        final_status=final_status,
                        final_seed=block_seed,
                        repairs_applied=tuple(repairs_applied),
                        final_metrics=last_metrics,
                        final_route=current_route,
                    )
                )

        run_sig = json.dumps(
            {"ir": director_ir.ir_sha256, "dry_run": dry_run, "seed": seed, "autonomous": autonomous},
            sort_keys=True,
            allow_nan=False,
        )
        run_id = f"run_{hashlib.sha256(run_sig.encode('utf-8')).hexdigest()[:12]}"

        hero_path_str = ""
        result = AnytimeDirectorResult(
            run_id=run_id,
            dry_run=dry_run,
            autonomous=autonomous,
            verified_pass=all_blocks_passed,
            wish_spec=spec,
            research_primitives=primitives,
            divergent=divergent,
            director_ir=director_ir,
            ir_validation=ir_val,
            block_traces=tuple(traces),
            rejected_trace=tuple(rejected_trace),
            sibling_backends={
                "blackboard": divergent.blackboard_backend,
                "conformal_pruner": pruner_backend,
                "critic_gates": critic_backend_used,
                "surgical_repair": repair_backend_used,
                "video_backend": str(selected_backend.get("backend_id") or "minimax_h3"),
                "execution_mode": eff_execution_mode,
                "native_writer_kind": native_writer_kind,
                **runtime_info,
            },
            selected_backend=selected_backend,
            hero_package_path=hero_path_str,
            execution_mode=eff_execution_mode,
            external_daemons_called=external_daemons_called,
            native_writer_kind=native_writer_kind,
            native_engine_plan=native_engine_plan,
        )

        if out_dir is not None:
            target_dir = Path(out_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            hero_file = target_dir / "hero_package.json"
            _write_json_strict(target_dir / "wish_spec.json", spec.to_dict())
            _write_json_strict(target_dir / "director_ir.json", director_ir.to_dict())
            payload = result.to_dict()
            # Keep relative path if inside studio_root to avoid storing user-home paths.
            try:
                rel_hero = hero_file.resolve().relative_to(self.studio_root.resolve()).as_posix()
            except ValueError:
                rel_hero = hero_file.name
            payload["hero_package_path"] = rel_hero
            _write_json_strict(hero_file, payload)
            result = AnytimeDirectorResult(**{**result.__dict__, "hero_package_path": rel_hero})

        return result


class UCB1DirectionSelector:
    """Deterministic UCB1 bandit selector over candidate creative/repair directions."""

    def __init__(self, arms: Sequence[str] = (), *, exploration_c: float = 1.41421356237) -> None:
        c = float(exploration_c)
        if not math.isfinite(c) or c < 0.0:
            raise ValueError(f"exploration_c must be finite and >= 0.0, got {exploration_c!r}")
        self.exploration_c = c
        self.counts: dict[str, int] = {}
        self.totals: dict[str, float] = {}
        self.total_pulls: int = 0
        for arm in arms:
            self.register_arm(arm)

    def register_arm(self, arm_id: str) -> None:
        key = str(arm_id or "").strip()
        if not key:
            raise ValueError("arm_id must be non-empty")
        self.counts.setdefault(key, 0)
        self.totals.setdefault(key, 0.0)

    def record(self, arm_id: str, reward: float) -> None:
        r = float(reward)
        if not math.isfinite(r):
            raise ValueError(f"reward must be finite, got {reward!r}")
        self.register_arm(arm_id)
        key = str(arm_id).strip()
        self.counts[key] += 1
        self.totals[key] += r
        self.total_pulls += 1

    def score(self, arm_id: str) -> float:
        key = str(arm_id or "").strip()
        n = self.counts.get(key, 0)
        if n <= 0 or self.total_pulls <= 0:
            return float("inf")
        mean = self.totals[key] / float(n)
        return mean + self.exploration_c * math.sqrt(math.log(max(1, self.total_pulls)) / float(n))

    def select(self, arm_ids: Sequence[str] | None = None) -> str:
        pool = [str(a).strip() for a in (arm_ids if arm_ids is not None else list(self.counts.keys())) if str(a).strip()]
        if not pool:
            raise ValueError("No arms available for UCB1 selection")
        for key in pool:
            self.register_arm(key)
        # Deterministic tie-breaking: first unpulled in given order, then highest score + lexicographical key.
        unpulled = [k for k in pool if self.counts[k] == 0]
        if unpulled:
            return unpulled[0]
        scored = sorted(pool, key=lambda k: (-self.score(k), k))
        return scored[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "exploration_c": round(self.exploration_c, 6),
            "total_pulls": self.total_pulls,
            "arms": {
                k: {
                    "count": self.counts[k],
                    "mean_reward": round(self.totals[k] / float(self.counts[k]), 6) if self.counts[k] > 0 else 0.0,
                }
                for k in sorted(self.counts)
            },
        }


def record_reflection_delta_credit(
    history: list[dict[str, Any]] | Sequence[Mapping[str, Any]],
    defect_code: str,
    score_before: float,
    score_after: float,
) -> dict[str, Any]:
    """Record ReFactor-style credit assignment for one surgical repair delta."""
    code = str(defect_code or "").strip()
    if not code:
        raise ValueError("defect_code must be non-empty")
    sb = float(score_before)
    sa = float(score_after)
    if not (math.isfinite(sb) and math.isfinite(sa)):
        raise ValueError("score_before and score_after must be finite")
    delta = round(sa - sb, 4)
    if delta > 0.0:
        outcome = "improved"
        credit_weight = 1.0
    elif delta < 0.0:
        outcome = "regressed"
        credit_weight = -1.0
    else:
        outcome = "neutral"
        credit_weight = 0.0

    entry: dict[str, Any] = {
        "step_index": len(history),
        "defect_code": code,
        "score_before": round(sb, 4),
        "score_after": round(sa, 4),
        "delta": delta,
        "outcome": outcome,
        "credit_weight": credit_weight,
    }
    if isinstance(history, list):
        history.append(entry)
    matching = [float(h["delta"]) for h in history if str(h.get("defect_code")) == code and "delta" in h]
    if not isinstance(history, list):
        matching.append(delta)
    entry["defect_mean_delta"] = round(sum(matching) / float(len(matching)), 4)
    entry["history_len"] = len(history) if isinstance(history, list) else len(history) + 1
    json.dumps(entry, allow_nan=False)
    return entry
