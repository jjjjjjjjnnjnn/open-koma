# SPDX-License-Identifier: Apache-2.0
"""Rendering helpers, dry-run simulator, and lazy runtime callback builders."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import os
from pathlib import Path
from typing import Any

from koma_h3.core.paths import find_ffmpeg, probe_cuda_runtime
from koma_h3.runtime.backend_registry import VideoBackendSpec, select_backend
from koma_h3.wish_brain.director_ir import DirectorIR, NarrativeBlock

RendererCallback = Callable[[NarrativeBlock, int, int, dict[str, Any], str | None], dict[str, Any]]


def simulated_dry_run_render(
    block: NarrativeBlock,
    attempt: int,
    seed: int,
    route: dict[str, Any],
    repair_action: str | None,
) -> dict[str, Any]:
    """Deterministic CPU-only simulation exercising surgical repair on block_02 attempt 0."""
    _ = (seed, route)
    if block.index == 1 and attempt == 0 and repair_action is None:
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


def write_json_strict(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def collect_native_missing_dependencies(native_result: Mapping[str, Any]) -> list[str]:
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


def resolve_video_backend(
    backend: str = "auto",
    *,
    vram_gb: float = 8.0,
    apache_only: bool = False,
) -> VideoBackendSpec:
    """Resolve video backend spec via koma_h3.runtime.backend_registry (zero torch)."""
    return select_backend(backend=backend, vram_gb=vram_gb, apache_only=apache_only)


def make_live_runtime_renderer(
    *,
    studio_root: Path,
    ir: DirectorIR,
    work_dir: Path,
    use_frame0_guide: bool = True,
    selected_backend: Mapping[str, Any] | None = None,
) -> tuple[RendererCallback | None, dict[str, str]]:
    """Build lazy koma_h3.runtime callback for dry_run=False (zero top-level torch)."""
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
        cadence_fn = None

    upscale_fn = None
    try:
        from koma_h3.runtime import upscale_4k as up_mod  # type: ignore[import-not-found]

        fn = getattr(up_mod, "upscale_to_target", None)
        if callable(fn):
            upscale_fn = fn
            info["upscale_4k"] = "koma_h3.runtime.upscale_4k.upscale_to_target"
    except (ImportError, ModuleNotFoundError):
        upscale_fn = None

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
            return {"status": "runtime_unavailable", "error": f"{type(exc).__name__}: {exc}", "draft_score": 0.0, "intent_score": 0.0}

        if res.get("status") == "error":
            return {"status": "runtime_unavailable", "error": str(res.get("error") or "runtime_render_error"), "draft_score": 0.0, "intent_score": 0.0}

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
                    up_res = upscale_fn(cur_mp4, up_mp4, target_resolution=ir.resolution, upscaler=ir.upscaler, manifest_path=manifest_path)
                    res["upscale_result"] = dict(up_res) if isinstance(up_res, Mapping) else {"status": "ok"}
                    if up_mp4.is_file():
                        res["final_mp4"] = str(up_mp4)
                except Exception as exc:
                    res["upscale_error"] = f"{type(exc).__name__}: {exc}"
        return res

    return _cb, info


__all__ = [
    "RendererCallback",
    "collect_native_missing_dependencies",
    "make_live_runtime_renderer",
    "resolve_video_backend",
    "simulated_dry_run_render",
    "write_json_strict",
]
