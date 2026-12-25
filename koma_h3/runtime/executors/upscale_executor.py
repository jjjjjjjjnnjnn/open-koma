"""Stage 3 anime cadence and neural Real-CUGAN 4K finish executor (Apache-2.0).

Invokes `koma_h3._workers.upscale_worker` via `-m` (zero inline Python-in-string scripts,
zero heavy top-level imports).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from koma_h3._workers import build_worker_command
from koma_h3.contracts_types import StageExecutionReport
from koma_h3.runtime.executors.voice_helpers import lazy_cuda_empty_cache, sha256_file
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy
from koma_h3.wish_brain._acting_grammar_data import EFF_DPS_TARGET_BAND


class NativeVideoFinishExecutor:
    """Zero-daemon Stage 3 anime cadence & neural Real-CUGAN 4K finish executor."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        upscale_model_path: Path | str | None = None,
        apply_cadence: bool = True,
        satsuei_polish: bool = True,
        use_gpu: bool = True,
        upscale_python_exe: Path | str | None = None,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        self.upscale_model_path: Path | None = Path(upscale_model_path) if upscale_model_path is not None else None
        self.apply_cadence = bool(apply_cadence)
        self.satsuei_polish = bool(satsuei_polish)
        self.use_gpu = bool(use_gpu)
        if upscale_python_exe is not None:
            raw_exe = str(upscale_python_exe).strip()
            self.policy.assert_no_external_url(raw_exe)
            self.upscale_python_exe: Path | None = Path(raw_exe) if raw_exe else None
        else:
            self.upscale_python_exe = None

    def _build_finish_plan(self, ir: Any, *, dry_run: bool) -> dict[str, Any]:
        return {
            "cadence_target": {
                "mode": "on-2s",
                "apply_cadence": self.apply_cadence,
                "target_eff_dps_band": [EFF_DPS_TARGET_BAND[0], EFF_DPS_TARGET_BAND[1]],
            },
            "upscale_4k_backend": "spandrel_in_process",
            "target_resolution": [int(ir.target_width), int(ir.target_height)],
            "satsuei_polish": self.satsuei_polish,
            "planned_holds": [[round(float(a), 4), round(float(b), 4)] for a, b in ir.planned_holds],
            "dry_run": bool(dry_run),
        }

    def execute_finish(
        self,
        ir: Any,
        *,
        input_video: Path | None = None,
        voice_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
    ) -> StageExecutionReport:
        _ = voice_report
        finish_plan = self._build_finish_plan(ir, dry_run=dry_run)
        if dry_run or input_video is None:
            return StageExecutionReport(
                stage_id="stage_3_finish", status="plan_only", backend_id="native_video_finish_planner",
                artifacts={"finish_plan": finish_plan}, metrics={"frames_upscaled": 0},
                error="" if dry_run else "no_input_video_supplied",
            )
        src = Path(input_video)
        if not src.is_file():
            return StageExecutionReport(
                stage_id="stage_3_finish", status="blocked_dependency", backend_id="spandrel_real_cugan_4k",
                artifacts={"finish_plan": finish_plan}, metrics={"frames_upscaled": 0},
                error=f"input_video_missing: {src.name}",
            )
        model_p = self.upscale_model_path
        if self.use_gpu and (model_p is None or not model_p.is_file()):
            return StageExecutionReport(
                stage_id="stage_3_finish", status="blocked_dependency", backend_id="spandrel_real_cugan_4k",
                artifacts={"finish_plan": finish_plan}, metrics={"frames_upscaled": 0},
                error="upscale_model_path_missing",
            )

        work_root = Path(out_dir) if out_dir is not None else src.parent
        work_root.mkdir(parents=True, exist_ok=True)
        cur_src = src
        cadence_metrics: dict[str, Any] = {}
        if self.apply_cadence:
            try:
                from koma_h3.satsuei.cadence_stream import apply_anime_cadence

                cad_mp4 = work_root / f"{src.stem}_cadence.mp4"
                cad_res = apply_anime_cadence(cur_src, cad_mp4, mode="on-2s", target_eff_dps=11.65)
                if cad_mp4.is_file():
                    cur_src = cad_mp4
                cadence_metrics = dict(cad_res) if isinstance(cad_res, dict) else {"status": "ok"}
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                cadence_metrics = {"skipped_reason": f"{type(exc).__name__}: {exc}"}

        out_mp4 = work_root / f"{src.stem}_{int(ir.target_width)}x{int(ir.target_height)}.mp4"
        in_proc_err = "in_process_upscale_unavailable: spandrel not installed"
        if importlib.util.find_spec("spandrel") is not None:
            try:
                import spandrel  # type: ignore[import-not-found]  # noqa: F401
                import torch  # type: ignore[import-not-found]
                from koma_h3.satsuei.canonical_upscale import upscale_video_real_cugan_streaming

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                res = upscale_video_real_cugan_streaming(
                    cur_src, out_mp4, model_path=model_p, target_width=int(ir.target_width),
                    target_height=int(ir.target_height), satsuei_polish=self.satsuei_polish, use_gpu=self.use_gpu,
                )
                peak_mib = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
                gc.collect()
                lazy_cuda_empty_cache()
                return StageExecutionReport(
                    stage_id="stage_3_finish", status="executed_in_process",
                    backend_id=str(res.get("mode") or "spandrel_real_cugan_4k"),
                    artifacts={"finish_plan": finish_plan, "output_mp4": str(out_mp4), "output_sha256": sha256_file(out_mp4)},
                    metrics={
                        "frame_count": int(res.get("frame_count", 0)), "width": int(res.get("width", ir.target_width)),
                        "height": int(res.get("height", ir.target_height)), "wall_s": float(res.get("wall_s", 0.0)),
                        "torch_peak_alloc_mib": peak_mib, "mode": str(res.get("mode") or ""), "cadence": cadence_metrics,
                    },
                    error="",
                )
            except ImportError as exc:
                in_proc_err = f"in_process_upscale_unavailable: {type(exc).__name__}: {exc}"

        if self.upscale_python_exe is not None and self.upscale_python_exe.is_file():
            job_path, res_path = work_root / "upscale_job.json", work_root / "upscale_result.json"
            repo_root = str(Path(__file__).resolve().parents[3])
            job_payload = {
                "repo_root": repo_root, "input_mp4": str(cur_src), "output_mp4": str(out_mp4),
                "model_path": str(model_p) if model_p is not None else None,
                "target_width": int(ir.target_width), "target_height": int(ir.target_height),
                "satsuei_polish": self.satsuei_polish, "use_gpu": self.use_gpu, "result_path": str(res_path),
            }
            job_path.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            existing_pp = env.get("PYTHONPATH", "").strip()
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
            proc = subprocess.run(
                build_worker_command(self.upscale_python_exe, "upscale_worker", job_path),
                env=env, capture_output=True, text=True, encoding="utf-8", check=False, timeout=300,
            )
            if proc.returncode != 0 or not res_path.is_file() or not out_mp4.is_file():
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                return StageExecutionReport(
                    stage_id="stage_3_finish", status="blocked_dependency", backend_id="spandrel_real_cugan_4k",
                    artifacts={"finish_plan": finish_plan}, metrics={"frames_upscaled": 0},
                    error=f"upscale_subprocess_failed(rc={proc.returncode}): {tail}",
                )
            res = json.loads(res_path.read_text(encoding="utf-8"))
            return StageExecutionReport(
                stage_id="stage_3_finish", status="executed_local_subprocess",
                backend_id=str(res.get("mode") or "spandrel_real_cugan_4k"),
                artifacts={"finish_plan": finish_plan, "output_mp4": str(out_mp4), "output_sha256": sha256_file(out_mp4)},
                metrics={
                    "frame_count": int(res.get("frame_count", 0)), "width": int(res.get("width", ir.target_width)),
                    "height": int(res.get("height", ir.target_height)), "wall_s": float(res.get("wall_s", 0.0)),
                    "torch_peak_alloc_mib": float(res.get("torch_peak_alloc_mib", 0.0)),
                    "mode": str(res.get("mode") or ""), "cadence": cadence_metrics,
                },
                error="",
            )

        return StageExecutionReport(
            stage_id="stage_3_finish", status="blocked_dependency", backend_id="spandrel_real_cugan_4k",
            artifacts={"finish_plan": finish_plan}, metrics={"frames_upscaled": 0},
            error=in_proc_err or "spandrel_runtime_not_installed",
        )


__all__ = ["NativeVideoFinishExecutor"]
