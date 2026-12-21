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
import os
from pathlib import Path
from typing import Any

from koma_h3.audio_acting.acting_router import route_acting_audio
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

STUDIO_ROOT = Path(__file__).resolve().parents[2]

RendererCallback = Callable[[NarrativeBlock, int, int, dict[str, Any], str | None], dict[str, Any]]

_BUILTIN_REPAIR_MAP: dict[str, str] = {
    "local_visual_defect": "fun_controlnet_masked_inpaint",
    "audio_flat_or_lip_drift": "add_guide_acting_audio_reinject",
    "audio_flat_monotone": "add_guide_acting_audio_reinject",
    "silent_mouth_twitch": "add_guide_acting_audio_reinject",
    "plastic_3d_ai_slop": "cel_anchor_and_stg_boost",
    "seam_color_jump": "expand_add_guide_bridge_and_normalize",
    "asymmetric_trait_flip": "qwen_edit_frame0_anchor",
    "dead_freeze_motion": "video_t1_noise_branch",
    "white_border_blowout": "tighten_luma_ceiling",
    "truncated_vo": "regenerate_voice_first",
    "cliche_slop": "concept_rediverge",
    "cadence_eff_dps_out_of_band": "apply_anime_cadence_resample",
    "lighting_pop_discontinuity": "enable_frame0_guide_lighting_lock",
    "static_secondary_actor": "inject_listener_reaction_beat",
    "audio_true_peak_exceeded": "apply_audio_true_peak_limiter",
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "dry_run": self.dry_run,
            "autonomous": self.autonomous,
            "verified_pass": self.verified_pass,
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


def _try_make_pruner() -> tuple[Any | None, str]:
    try:
        from koma_h3.harness import conformal_seed_pruner as csp  # type: ignore[import-not-found]
    except Exception:
        return None, "builtin_pruner"
    cls = getattr(csp, "DualThresholdConformalPruner", None)
    if cls is None:
        return None, "builtin_pruner"
    from_cal = getattr(cls, "from_calibration", None)
    if callable(from_cal):
        try:
            # Nonconformity/loss scores (lower is better): good <= 0.28, bad >= 0.48.
            pruner = from_cal(
                good_scores=[0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24],
                bad_scores=[0.50, 0.54, 0.58, 0.62, 0.66, 0.70, 0.74, 0.78, 0.82, 0.86],
                alpha_accept=0.10,
                alpha_abort=0.10,
            )
            return pruner, "koma_h3.harness.conformal_seed_pruner"
        except Exception:
            pass
    try:
        return cls(tau_accept=0.25, tau_abort=0.52), "koma_h3.harness.conformal_seed_pruner"
    except Exception:
        return None, "builtin_pruner"


def _pruner_decide(pruner: Any | None, score: float, step_k: int, max_k: int) -> str:
    # Sibling DualThresholdConformalPruner expects nonconformity loss (lower is better).
    loss_score = max(0.0, min(1.0, 1.0 - float(score)))
    if pruner is not None:
        fn = getattr(pruner, "decide_step", None)
        if callable(fn):
            try:
                decision = fn(loss_score, step_k, max_k)
                if isinstance(decision, str) and decision in ("accept", "continue", "abort"):
                    return decision
            except Exception:
                pass
    if score >= 0.78:
        return "accept"
    if step_k >= max_k - 1 and score < 0.45:
        return "abort"
    return "continue"


def _route_repair_action(defect_code: str) -> tuple[str, str]:
    try:
        from koma_h3.harness import surgical_repair as sr  # type: ignore[import-not-found]
    except Exception:
        sr = None
    if sr is not None:
        for fn_name in ("route_defect", "route_surgical_repair", "select_repair_action", "map_defect_to_repair"):
            fn = getattr(sr, fn_name, None)
            if callable(fn):
                try:
                    res = fn(defect_code)
                    if isinstance(res, str) and res:
                        return res, "koma_h3.harness.surgical_repair"
                    if isinstance(res, Mapping) and res.get("action"):
                        return str(res["action"]), "koma_h3.harness.surgical_repair"
                    action_attr = getattr(res, "action", None)
                    if action_attr:
                        return str(action_attr), "koma_h3.harness.surgical_repair"
                except Exception:
                    continue
    return _BUILTIN_REPAIR_MAP.get(defect_code, "fun_controlnet_masked_inpaint"), "builtin_repair_router"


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


def _evaluate_block_metrics(block: NarrativeBlock, metrics: Mapping[str, Any], ir: DirectorIR) -> tuple[bool, list[str], str]:
    """Use sibling critic_gates.evaluate_block_gates with normalized metric keys."""
    norm_metrics = _normalize_critic_metrics(metrics)
    try:
        from koma_h3.critic import critic_gates as cg  # type: ignore[import-not-found]
    except Exception:
        cg = None

    if cg is not None:
        fn = getattr(cg, "evaluate_block_gates", None)
        if callable(fn):
            try:
                res = fn(
                    norm_metrics,
                    thresholds={"max_border_luma_255": ir.border_luma_ceiling, "max_mean_luma_255": ir.border_luma_ceiling},
                    block_id=block.block_id,
                )
                if isinstance(res, Mapping) and "overall_pass" in res:
                    defects_raw = res.get("defects") or res.get("defect_traces") or []
                    codes = [
                        str(d.get("defect_code") or d.get("code") or d) if isinstance(d, Mapping) else str(getattr(d, "defect_code", d))
                        for d in defects_raw
                    ]
                    return bool(res["overall_pass"]), list(dict.fromkeys(codes)), "koma_h3.critic.critic_gates"
            except Exception:
                pass

    defects: list[str] = []
    if float(norm_metrics.get("border_luma_255", 120.0)) > ir.border_luma_ceiling:
        defects.append("white_border_blowout")
    if float(norm_metrics.get("frozen_ratio", 0.0)) >= 0.90:
        defects.append("dead_freeze_motion")
    if float(norm_metrics.get("f0_pitch_iqr_st", 2.0)) < 0.75:
        defects.append("audio_flat_or_lip_drift")
    if float(norm_metrics.get("abs_lag_ms", 12.0)) > 40.0:
        defects.append("audio_flat_or_lip_drift")
    if float(norm_metrics.get("silent_mouth_twitch_score", 0.0)) > 0.25:
        defects.append("audio_flat_or_lip_drift")
    if float(norm_metrics.get("clip_ratio", 0.0)) > 0.005:
        defects.append("truncated_vo")
    if bool(norm_metrics.get("mirrored_clip", False)):
        defects.append("asymmetric_trait_flip")
    if float(norm_metrics.get("seam_luma_delta_255", 0.0)) > 18.0:
        defects.append("seam_color_jump")
    if float(norm_metrics.get("intent_score", 90.0)) < 80.0:
        defects.append("cliche_slop")
    return len(defects) == 0, list(dict.fromkeys(defects)), "builtin_critic_gates"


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


def _resolve_video_backend(
    backend: str = "auto",
    *,
    vram_gb: float = 8.0,
    apache_only: bool = False,
) -> dict[str, Any]:
    """Lazily resolve video backend via koma_h3.runtime.backend_registry (zero torch)."""
    from koma_h3.runtime.backend_registry import select_backend

    spec = select_backend(backend=backend, vram_gb=vram_gb, apache_only=apache_only)
    return spec.to_dict()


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
    except Exception:
        pass

    upscale_fn = None
    try:
        from koma_h3.runtime import upscale_4k as up_mod  # type: ignore[import-not-found]

        fn = getattr(up_mod, "upscale_to_target", None)
        if callable(fn):
            upscale_fn = fn
            info["upscale_4k"] = "koma_h3.runtime.upscale_4k.upscale_to_target"
    except Exception:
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
    ) -> None:
        self.studio_root = Path(studio_root) if studio_root is not None else STUDIO_ROOT
        self.vault = vault if vault is not None else CastWorldVault(seed_defaults=True)
        self.researcher = SelfResearcher(
            intel_dir=intel_dir if intel_dir is not None else (self.studio_root / "intel"),
            engram_vault=engram_vault,
        )
        self.rules_path = rules_path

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
        selected_backend = _resolve_video_backend(
            backend=spec.backend,
            vram_gb=8.0,
            apache_only=spec.apache_only,
        )
        cast_anchors = self.vault.resolve_cast(spec.cast_ids, include_worlds=True)
        primitives = tuple(self.researcher.research(spec.raw_wish, intent_flags=spec.intent_flags, top_k=6))
        divergent = generate_divergent_concepts(spec, research_primitives=primitives, k=5)
        director_ir = compile_director_ir(spec, divergent.winner, cast_anchors=cast_anchors, strict_anti_ai=True)
        ir_val = validate_director_ir(director_ir)

        pruner, pruner_backend = _try_make_pruner()
        critic_backend_used = "builtin_critic_gates"
        repair_backend_used = "builtin_repair_router"
        runtime_info: dict[str, str] = {}

        render_cb = renderer_fn
        if render_cb is None:
            if dry_run:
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
                    def _unavailable_cb(
                        block: NarrativeBlock,
                        attempt: int,
                        seed_val: int,
                        route: dict[str, Any],
                        repair_action: str | None,
                    ) -> dict[str, Any]:
                        _ = (block, attempt, seed_val, route, repair_action)
                        return {
                            "status": "runtime_unavailable",
                            "error": "koma_h3.runtime.memory_orchestrator.render_wish_block or config/h3_model_manifest.json unavailable",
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
        for block in director_ir.blocks:
            attempts: list[dict[str, Any]] = []
            repairs_applied: list[str] = []
            current_route = dict(block.acting_route)
            repair_action: str | None = None
            block_seed = int(seed) + block.index * 101
            passed = False
            last_metrics: dict[str, Any] = {}

            for att in range(max(1, int(max_attempts_per_block))):
                metrics = dict(render_cb(block, att, block_seed, current_route, repair_action))
                last_metrics = metrics
                if metrics.get("status") == "runtime_unavailable":
                    attempts.append({
                        "attempt": att,
                        "seed": block_seed,
                        "status": "runtime_unavailable",
                        "error": str(metrics.get("error") or "runtime unavailable"),
                        "gate_pass": False,
                        "defect_codes": ["runtime_unavailable"],
                    })
                    passed = False
                    break
                draft_score = float(metrics.get("draft_score", 0.85))
                prune_decision = _pruner_decide(pruner, draft_score, att, max_attempts_per_block)
                gate_ok, defect_codes, c_backend = _evaluate_block_metrics(block, metrics, director_ir)
                critic_backend_used = c_backend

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
                next_repair, r_backend = _route_repair_action(primary_defect)
                repair_backend_used = r_backend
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

            traces.append(
                BlockExecutionTrace(
                    block_id=block.block_id,
                    attempts=tuple(attempts),
                    final_status="passed" if passed else "failed",
                    final_seed=block_seed,
                    repairs_applied=tuple(repairs_applied),
                    final_metrics=last_metrics,
                    final_route=current_route,
                )
            )

        run_sig = json.dumps(
            {"ir": director_ir.ir_sha256, "dry_run": dry_run, "seed": seed, "autonomous": autonomous},
            sort_keys=True,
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
                **runtime_info,
            },
            selected_backend=selected_backend,
            hero_package_path=hero_path_str,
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
