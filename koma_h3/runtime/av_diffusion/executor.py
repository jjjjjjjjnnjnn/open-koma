"""Native in-process Stage 2 diffusers Video DiT executor (zero top-level ML imports)."""

from __future__ import annotations

from collections.abc import Sequence
import gc
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from koma_h3.contracts_types import StageExecutionReport
from koma_h3.runtime.av_diffusion.discovery import (
    discover_local_video_models,
    load_diffusers_pipeline,
)
from koma_h3.runtime.av_diffusion.media import (
    _write_video_frames_mp4,
    _write_video_frames_png_strip,
)
from koma_h3.runtime.av_diffusion.stages import (
    run_stage_2a_text_encode,
    run_stage_2b_dit_denoise,
    run_stage_2c_vae_decode,
)
from koma_h3.runtime.av_diffusion.utils import (
    _DEFAULT_NEGATIVE_PROMPT,
    _infer_video_family,
    _lazy_cuda_empty_cache,
    _load_prompt_pair_cache,
    _strip_subtitles,
    _supports_kwarg,
    check_module_available,
    compute_prompt_pair_cache_key,
    resolve_configured_dtype_name,
    verify_wan22_ti2v_5b_channel_contract,
)
from koma_h3.runtime.native_av_ops import (
    LayerStreamBudgetPlanner,
    MOSAICacheScheduler,
    NativePrefixMaskSchedule,
    SinkFrameRoPEPhaseShift,
)
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy, VRAMStageGuard
from koma_h3.runtime.step_cache import FixedScheduleStepCache, StepCacheConfig


class NativeDiffusersAVExecutor:
    """Atomic Stage 2 Video DiT executor running local diffusers models strictly in-process."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        model_path: Path | str | None = None,
        diffusers_base_path: Path | str | None = None,
        search_dirs: Sequence[Path | str] | None = None,
        enable_ltx2: bool = False,
        use_stream: bool = False,
        low_cpu_mem_usage: bool = True,
        record_stream: bool = False,
        num_blocks_per_group: int = 1,
        prompt_max_length: int = 512,
        prompt_cache_dir: Path | str | None = None,
        decode_dtype: str | None = None,
        step_cache_config: StepCacheConfig | None = None,
        expert_switch_step: int | None = None,
        post_switch_warmup_steps: int = 2,
        vram_probe_fn: Any | None = None,
        rss_probe_fn: Any | None = None,
        device_used_probe_fn: Any | None = None,
        private_bytes_probe_fn: Any | None = None,
        _pipeline_factory: Any | None = None,
        _video_writer_fn: Any | None = None,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        if model_path is not None:
            self.policy.assert_no_external_url(str(model_path))
            self._model_path: Path | None = Path(model_path)
        else:
            self._model_path = None
        if diffusers_base_path is not None:
            self.policy.assert_no_external_url(str(diffusers_base_path))
            self._diffusers_base_path: Path | None = Path(diffusers_base_path)
        else:
            self._diffusers_base_path = None
        self._search_dirs: tuple[Path, ...] = tuple(Path(d) for d in (search_dirs or ()))
        self.enable_ltx2 = bool(enable_ltx2)
        self.use_stream = bool(use_stream)
        self.low_cpu_mem_usage = bool(low_cpu_mem_usage)
        self.record_stream = bool(record_stream)
        self.num_blocks_per_group = max(1, int(num_blocks_per_group))
        self.prompt_max_length = max(1, int(prompt_max_length))
        self.decode_dtype: str | None = (
            resolve_configured_dtype_name(decode_dtype) if decode_dtype is not None else None
        )
        if prompt_cache_dir is not None and str(prompt_cache_dir).strip():
            self.policy.assert_no_external_url(str(prompt_cache_dir))
            self._prompt_cache_dir: Path | None = Path(prompt_cache_dir)
        else:
            self._prompt_cache_dir = None
        self.step_cache_config = step_cache_config
        self.expert_switch_step = expert_switch_step
        self.post_switch_warmup_steps = int(post_switch_warmup_steps)
        self._vram_probe_fn = vram_probe_fn
        self._rss_probe_fn = rss_probe_fn
        self._device_used_probe_fn = device_used_probe_fn
        self._private_bytes_probe_fn = private_bytes_probe_fn
        self._pipeline_factory = _pipeline_factory
        self._video_writer_fn = _video_writer_fn

    def discover_local_video_models(
        self,
        search_dirs: Sequence[Path | str] | None = None,
    ) -> list[dict[str, Any]]:
        return discover_local_video_models(
            enable_ltx2=self.enable_ltx2,
            base_search_dirs=self._search_dirs,
            search_dirs=search_dirs,
        )

    def _build_av_prompts(self, ir: Any) -> tuple[str, str]:
        blocks = list(getattr(ir, "blocks", None) or ())
        forbidden = [str(getattr(b, "dialogue_zh", "") or "").strip() for b in blocks]
        forbidden = [x for x in forbidden if x]
        concept = _strip_subtitles(str(getattr(ir, "physical_concept", "") or ""), forbidden)
        b0 = blocks[0] if blocks else None
        framing = str(getattr(b0, "camera_framing", "") or "MS") if b0 is not None else "MS"
        focal = getattr(b0, "focal_length_mm", None) if b0 is not None else None
        parts: list[str] = []
        if concept:
            parts.append(concept)
        if focal is not None:
            parts.append(f"{framing} framing, {int(focal)}mm lens")
        parts.append("No subtitles, no captions, no text overlays.")
        prompt = _strip_subtitles(". ".join(p.strip().rstrip(".") for p in parts if p.strip()) + ".", forbidden)
        neg = str(getattr(b0, "negative_prompt_safe", "") or "").strip() if b0 is not None else ""
        return prompt, (neg or _DEFAULT_NEGATIVE_PROMPT)

    def _build_plans(self, ir: Any, *, eff_use_stream: bool) -> dict[str, Any]:
        blocks = list(getattr(ir, "blocks", None) or ())
        steps = max(1, int(getattr(ir, "steps", 8) or 8))
        layer_plan = LayerStreamBudgetPlanner.plan_layer_streaming(vram_budget_mib=self.policy.vram_budget_mib)
        cuda_kernels = LayerStreamBudgetPlanner.probe_native_cuda_kernels()
        prefix_plans: list[dict[str, Any]] = []
        rope_plans: list[dict[str, Any]] = []
        mosaic_plans: list[dict[str, Any]] = []
        for idx, blk in enumerate(blocks):
            fc = max(1, int(getattr(blk, "frame_count", 25) or 25))
            fps = max(1, int(getattr(blk, "fps", 24) or 24))
            ov = min(39, max(0, fc - 1))
            prefix_plans.append(NativePrefixMaskSchedule.build_prefix_mask(total_frames=fc, overlap_frames=ov, fps=fps))
            rope_plans.append(SinkFrameRoPEPhaseShift.compute_block_phase_offsets(block_index=idx, frames_per_block=fc, overlap_frames=ov))
            mosaic_plans.append(MOSAICacheScheduler.compute_cache_schedule(steps=steps, flat_cel_hint=0.80, max_consecutive_skip=1))
        return {
            "layer_stream_plan": layer_plan,
            "prefix_mask_plan": prefix_plans,
            "rope_phase_plan": rope_plans,
            "mosaic_cache_plan": mosaic_plans,
            "native_cuda_kernels": cuda_kernels,
            "use_stream": bool(eff_use_stream),
            "low_cpu_mem_usage": self.low_cpu_mem_usage,
            "record_stream": self.record_stream,
            "num_blocks_per_group": self.num_blocks_per_group,
            "enable_ltx2": self.enable_ltx2,
            "ltx_backend_profiles": {
                "ltx_video_09x": {
                    "mode": "dialogue_first_external_tts",
                    "audio_source": "external_qwen3_tts",
                    "joint_av_native": False,
                    "opt_in_required": False,
                    "separate_connector_vocoder_budget": False,
                },
                "ltx_2": {
                    "mode": "joint_av_native",
                    "audio_source": "integrated_audio_branch",
                    "joint_av_native": True,
                    "opt_in_required": True,
                    "separate_connector_vocoder_budget": True,
                    "enabled": self.enable_ltx2,
                },
            },
            "local_files_only": True,
            "sub_stage_plan": ["text_encode", "dit_denoise", "vae_decode"],
        }

    def _resolve_wan_diffusers_base_dir(self) -> Path | None:
        if self._diffusers_base_path is not None and (self._diffusers_base_path / "model_index.json").is_file():
            return self._diffusers_base_path
        for item in self.discover_local_video_models():
            if item.get("family") == "wan22_ti2v_5b" and item.get("format") == "diffusers_dir":
                cand = Path(str(item["path"]))
                if (cand / "model_index.json").is_file():
                    return cand
        return None

    def _load_diffusers_pipeline(
        self,
        resolved_path: Path,
        family: str,
        torch_mod: Any,
        *,
        init_image_path: Path | str | None = None,
        skip_text_encoder: bool = False,
    ) -> tuple[Any, str]:
        return load_diffusers_pipeline(
            resolved_path,
            family,
            torch_mod,
            enable_ltx2=self.enable_ltx2,
            resolve_wan_base_dir_fn=self._resolve_wan_diffusers_base_dir,
            init_image_path=init_image_path,
            skip_text_encoder=skip_text_encoder,
        )

    def _blocked(
        self,
        artifacts: dict[str, Any],
        *,
        block_count: int,
        mode: str,
        init_image_str: str,
        prompt_cache_hit: bool,
        prompt_cache_path_str: str,
        eff_use_stream: bool,
        error: str,
        status: str = "blocked_dependency",
        metrics_extra: dict[str, Any] | None = None,
    ) -> StageExecutionReport:
        metrics: dict[str, Any] = {
            "block_count": block_count,
            "mode": mode,
            "init_image_path": init_image_str,
            "prompt_cache_hit": bool(prompt_cache_hit),
            "prompt_cache_path": prompt_cache_path_str,
            "pixels_rendered": 0,
            "use_stream": eff_use_stream,
            "enable_ltx2": self.enable_ltx2,
            "local_files_only": True,
            "zero_http_daemons": True,
        }
        if metrics_extra:
            metrics.update(metrics_extra)
        return StageExecutionReport(
            stage_id="stage_2_av_diffusion",
            status=status,
            backend_id="native_diffusers_av",
            artifacts=artifacts,
            metrics=metrics,
            error=error,
        )

    def execute_diffusion(
        self,
        ir: Any,
        *,
        keyframe_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
        model_path: Path | str | None = None,
        use_stream: bool | None = None,
        init_image_path: Path | str | None = None,
        prompt_cache_dir: Path | str | None = None,
    ) -> StageExecutionReport:
        raw_model: Path | str | None = model_path if model_path is not None else self._model_path
        if raw_model is not None:
            self.policy.assert_no_external_url(str(raw_model))

        init_img_path: Path | None = None
        if init_image_path is not None and str(init_image_path).strip():
            self.policy.assert_no_external_url(str(init_image_path))
            init_img_path = Path(init_image_path)
        mode = "i2v" if init_img_path is not None else "t2v"
        init_image_str = str(init_img_path) if init_img_path is not None else ""

        eff_cache_dir: Path | None = self._prompt_cache_dir
        if prompt_cache_dir is not None and str(prompt_cache_dir).strip():
            self.policy.assert_no_external_url(str(prompt_cache_dir))
            eff_cache_dir = Path(prompt_cache_dir)

        eff_use_stream = self.use_stream if use_stream is None else bool(use_stream)
        plans = self._build_plans(ir, eff_use_stream=eff_use_stream)
        discovered = self.discover_local_video_models()
        prompt, neg_prompt = self._build_av_prompts(ir)
        keyframe_path = ""
        if keyframe_report is not None:
            kp = keyframe_report.artifacts.get("output_path")
            if isinstance(kp, str) and kp.strip():
                keyframe_path = kp.strip()

        blocks = list(getattr(ir, "blocks", None) or ())
        eff_steps = max(1, int(getattr(ir, "steps", 8) or 8))
        eff_w = int(getattr(ir, "width", 832) or 832)
        eff_h = int(getattr(ir, "height", 480) or 480)
        eff_frames = int(getattr(blocks[0], "frame_count", 25) or 25) if blocks else 25
        eff_fps = float(getattr(blocks[0], "fps", 24) or 24) if blocks else 24.0
        cache_cfg = (
            self.step_cache_config
            if self.step_cache_config is not None
            else StepCacheConfig(every=2, keep_first_steps=min(2, eff_steps), keep_last_steps=min(2, eff_steps), total_steps=eff_steps)
        )
        base_artifacts: dict[str, Any] = {
            **plans,
            "mode": mode,
            "init_image_path": init_image_str,
            "prompt_cache_hit": False,
            "prompt_cache_path": "",
            "compiled_prompt": prompt,
            "negative_prompt": neg_prompt,
            "keyframe_input_path": keyframe_path,
            "discovered_models": discovered,
            "step_cache_config": cache_cfg.to_dict(),
            "expert_switch_step": self.expert_switch_step,
            "post_switch_warmup_steps": self.post_switch_warmup_steps,
            "offload_errors": [],
        }

        if dry_run:
            return self._blocked(base_artifacts, block_count=len(blocks), mode=mode, init_image_str=init_image_str, prompt_cache_hit=False, prompt_cache_path_str="", eff_use_stream=eff_use_stream, error="", status="plan_only")
        if init_img_path is not None and not init_img_path.is_file():
            return self._blocked(base_artifacts, block_count=len(blocks), mode=mode, init_image_str=init_image_str, prompt_cache_hit=False, prompt_cache_path_str="", eff_use_stream=eff_use_stream, error=f"init_image_not_found: {init_img_path}")

        resolved_path: Path | None = Path(raw_model) if raw_model is not None else (Path(str(discovered[0]["path"])) if discovered else None)
        family = (_infer_video_family(resolved_path) if resolved_path is not None else "wan22_ti2v_5b") or "wan22_ti2v_5b"
        if family == "ltx2" and not self.enable_ltx2:
            return self._blocked(base_artifacts, block_count=len(blocks), mode=mode, init_image_str=init_image_str, prompt_cache_hit=False, prompt_cache_path_str="", eff_use_stream=eff_use_stream, error="ltx2_opt_in_required")

        torch_mod: Any = None
        pipe: Any = None
        if self._pipeline_factory is None:
            missing = [dep for dep in ("torch", "diffusers") if not check_module_available(dep)]
            if missing:
                return self._blocked(base_artifacts, block_count=len(blocks), mode=mode, init_image_str=init_image_str, prompt_cache_hit=False, prompt_cache_path_str="", eff_use_stream=eff_use_stream, error=f"missing_dependency: {', '.join(missing)}")
            if resolved_path is None or not resolved_path.exists():
                err = f"model_path_not_found: {resolved_path}" if resolved_path is not None else "no_local_video_model_found"
                return self._blocked(base_artifacts, block_count=len(blocks), mode=mode, init_image_str=init_image_str, prompt_cache_hit=False, prompt_cache_path_str="", eff_use_stream=eff_use_stream, error=err)

        sub_guard = VRAMStageGuard(policy=self.policy, vram_probe_fn=self._vram_probe_fn, rss_probe_fn=self._rss_probe_fn, device_used_probe_fn=self._device_used_probe_fn, private_bytes_probe_fn=self._private_bytes_probe_fn)
        step_cache = FixedScheduleStepCache(cache_cfg, expert_switch_step=self.expert_switch_step, post_switch_warmup_steps=self.post_switch_warmup_steps)
        out_root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="koma_av_"))
        out_root.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_root / "stage2_av.mp4"

        encoder_rev = str(resolved_path.name) if resolved_path is not None else family
        prompt_dtype = "bfloat16"
        prompt_pair_cache_key = compute_prompt_pair_cache_key(prompt, neg_prompt, encoder_revision=encoder_rev, max_length=self.prompt_max_length, dtype=prompt_dtype)
        prompt_cache_file: Path | None = (eff_cache_dir / f"{prompt_pair_cache_key}.pt") if eff_cache_dir is not None else None
        prompt_cache_path_str = str(prompt_cache_file) if prompt_cache_file is not None else ""
        base_artifacts["prompt_cache_path"] = prompt_cache_path_str
        prompt_cache_hit = False
        offload_errors: list[dict[str, str]] = []
        encoded_state: dict[str, Any] = {"prompt_embeds": None, "negative_prompt_embeds": None, "text_encoder_unloaded": False, "prompt_pair_batched": False, "prompt_pair_cache_key": prompt_pair_cache_key, "prompt_max_length": self.prompt_max_length, "prompt_cache_hit": False, "prompt_cache_path": prompt_cache_path_str}
        denoise_state: dict[str, Any] = {"latents": None, "frames": None, "group_offload_kwargs": None, "vae_parked_on_cpu": False, "channel_contract": {"status": "skipped_non_wan", "ok": True}}
        decode_state: dict[str, Any] = {"tiling_enabled": False, "tiling_kwargs": {}, "vae_moved_to_cuda": False, "decode_mode": "none", "frames": None, "input_dtype": self.decode_dtype or "bfloat16"}

        try:
            if prompt_cache_file is not None and prompt_cache_file.is_file():
                cache_torch = sys.modules.get("torch")
                if cache_torch is None and check_module_available("torch"):
                    import torch as _cache_torch  # type: ignore[import-not-found]

                    cache_torch = _cache_torch
                loaded_pair = _load_prompt_pair_cache(prompt_cache_file, cache_torch)
                if loaded_pair is not None:
                    encoded_state["prompt_embeds"], encoded_state["negative_prompt_embeds"] = loaded_pair
                    encoded_state["text_encoder_unloaded"] = encoded_state["prompt_cache_hit"] = prompt_cache_hit = True
                    torch_mod = cache_torch

            if self._pipeline_factory is not None:
                fac_kwargs: dict[str, Any] = {"model_path": str(resolved_path) if resolved_path is not None else "", "family": family, "local_files_only": True}
                if _supports_kwarg(self._pipeline_factory, "init_image_path"):
                    fac_kwargs["init_image_path"] = init_image_str or None
                if _supports_kwarg(self._pipeline_factory, "skip_text_encoder"):
                    fac_kwargs["skip_text_encoder"] = prompt_cache_hit
                pipe = self._pipeline_factory(**fac_kwargs)
            else:
                if torch_mod is None:
                    import torch as _torch  # type: ignore[import-not-found]

                    torch_mod = _torch
                assert resolved_path is not None
                pipe, load_err = self._load_diffusers_pipeline(resolved_path, family, torch_mod, init_image_path=init_img_path, skip_text_encoder=prompt_cache_hit)
                if pipe is None:
                    return self._blocked({**base_artifacts, "prompt_cache_hit": prompt_cache_hit}, block_count=len(blocks), mode=mode, init_image_str=init_image_str, prompt_cache_hit=prompt_cache_hit, prompt_cache_path_str=prompt_cache_path_str, eff_use_stream=eff_use_stream, error=load_err or "diffusers_video_pipeline_unavailable")

            cuda_ok = bool(torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
            model_obj = getattr(pipe, "transformer", None) or getattr(pipe, "model", None)
            vae_obj = getattr(pipe, "vae", None)
            if family == "wan22_ti2v_5b":
                ch_check = verify_wan22_ti2v_5b_channel_contract(model_obj, vae_obj)
                denoise_state["channel_contract"] = ch_check
                if not ch_check["ok"]:
                    return self._blocked({**base_artifacts, "prompt_cache_hit": prompt_cache_hit, "channel_contract": ch_check}, block_count=len(blocks), mode=mode, init_image_str=init_image_str, prompt_cache_hit=prompt_cache_hit, prompt_cache_path_str=prompt_cache_path_str, eff_use_stream=eff_use_stream, error=f"wan22_channel_contract_mismatch: z_dim={ch_check['vae_z_dim']}, model_in={ch_check['model_in_channels']}, model_out={ch_check['model_out_channels']}")

            run_stage_2a_text_encode(sub_guard, pipe, family=family, prompt=prompt, neg_prompt=neg_prompt, prompt_max_length=self.prompt_max_length, prompt_dtype=prompt_dtype, prompt_cache_hit=prompt_cache_hit, prompt_cache_file=prompt_cache_file, torch_mod=torch_mod, vram_budget_mib=self.policy.vram_budget_mib, eff_frames=eff_frames, encoded_state=encoded_state, offload_errors=offload_errors)
            run_stage_2b_dit_denoise(sub_guard, pipe, step_cache, family=family, prompt=prompt, neg_prompt=neg_prompt, init_img_path=init_img_path, layer_plan=plans["layer_stream_plan"], vram_budget_mib=self.policy.vram_budget_mib, eff_steps=eff_steps, eff_frames=eff_frames, eff_w=eff_w, eff_h=eff_h, eff_use_stream=eff_use_stream, low_cpu_mem_usage=self.low_cpu_mem_usage, record_stream=self.record_stream, num_blocks_per_group=self.num_blocks_per_group, encoded_state=encoded_state, denoise_state=denoise_state, offload_errors=offload_errors)
            run_stage_2c_vae_decode(sub_guard, pipe, family=family, torch_mod=torch_mod, cuda_ok=cuda_ok, vram_budget_mib=self.policy.vram_budget_mib, eff_frames=eff_frames, eff_w=eff_w, eff_h=eff_h, configured_vae_dtype=self.decode_dtype, denoise_state=denoise_state, decode_state=decode_state, offload_errors=offload_errors)
        finally:
            if pipe is not None:
                del pipe
            gc.collect()
            _lazy_cuda_empty_cache()

        sub_telemetry = [r.to_dict() for r in sub_guard.records]
        planner_decisions = [d.to_dict() for d in sub_guard.planner_decisions]
        step_tel = step_cache.telemetry()
        decode_peak_mib = next((r["vram_peak_mib"] for r in sub_telemetry if r["stage_name"] == "stage_2c_vae_decode"), None)
        handoff_rss_mib = next((r["host_rss_after_unload_mib"] for r in sub_telemetry if r["stage_name"] == "stage_2a_text_encode"), None)
        _max_metric = lambda fld: round(max(vals), 2) if (vals := [float(r[fld]) for r in sub_telemetry if r.get(fld) is not None]) else None

        artifacts: dict[str, Any] = {
            **base_artifacts, "mode": mode, "init_image_path": init_image_str, "prompt_cache_hit": bool(prompt_cache_hit), "prompt_cache_path": prompt_cache_path_str,
            "sub_stages": sub_telemetry, "planner_decisions": planner_decisions, "step_cache_telemetry": step_tel,
            "text_encoder_unloaded": bool(encoded_state["text_encoder_unloaded"]), "prompt_pair_cache_key": str(encoded_state["prompt_pair_cache_key"]),
            "prompt_pair_batched": bool(encoded_state["prompt_pair_batched"]), "prompt_max_length": int(encoded_state["prompt_max_length"]),
            "text_encode_handoff_rss_mib": handoff_rss_mib, "channel_contract": denoise_state["channel_contract"],
            "group_offload_kwargs": denoise_state["group_offload_kwargs"], "vae_parked_on_cpu_during_denoise": bool(denoise_state["vae_parked_on_cpu"]),
            "vae_moved_to_cuda_for_decode": bool(decode_state["vae_moved_to_cuda"]), "vae_tiling_enabled": bool(decode_state["tiling_enabled"]),
            "vae_tiling_kwargs": dict(decode_state["tiling_kwargs"]), "vae_input_dtype": str(decode_state["input_dtype"]),
            "decode_mode": str(decode_state["decode_mode"]), "offload_errors": list(offload_errors),
        }
        metrics: dict[str, Any] = {
            "block_count": len(blocks), "mode": mode, "init_image_path": init_image_str, "prompt_cache_hit": bool(prompt_cache_hit),
            "prompt_cache_path": prompt_cache_path_str, "use_stream": eff_use_stream, "low_cpu_mem_usage": self.low_cpu_mem_usage,
            "record_stream": self.record_stream, "enable_ltx2": self.enable_ltx2, "local_files_only": True, "zero_http_daemons": True,
            "vae_decode_peak_mib": decode_peak_mib, "device_used_peak_mib": _max_metric("device_used_peak_mib"),
            "torch_allocated_peak_mib": _max_metric("torch_allocated_peak_mib"), "torch_reserved_peak_mib": _max_metric("torch_reserved_peak_mib"),
            "host_rss_peak_mib": _max_metric("host_rss_peak_mib"), "host_private_bytes_mib": _max_metric("host_private_bytes_mib"),
            "guard_counter_sources": {r["stage_name"]: r.get("guard_counter_source", "cpu_fallback") for r in sub_telemetry},
            "text_encode_handoff_rss_mib": handoff_rss_mib, "step_cache_total_calls": int(step_tel["total_calls"]),
            "step_cache_events": step_tel["cache_events"], "offload_error_count": len(offload_errors), "pixels_rendered": 0, "frames_written": 0,
        }

        frames_out = decode_state["frames"]
        if frames_out is None:
            return StageExecutionReport(stage_id="stage_2_av_diffusion", status="blocked_dependency", backend_id="native_diffusers_av", artifacts=artifacts, metrics=metrics, error="no_video_frames_decoded")

        out_strip = out_root / "stage2_av_strip.png"
        export_format = "mp4"
        try:
            if self._video_writer_fn is not None:
                n_written = int(self._video_writer_fn(frames_out, out_mp4, fps=eff_fps))
            else:
                from koma_h3.runtime.executors.voice_helpers import resolve_ffmpeg_executable

                if resolve_ffmpeg_executable() is not None:
                    n_written = _write_video_frames_mp4(frames_out, out_mp4, fps=eff_fps)
                else:
                    export_format = "png_strip"
                    n_written = _write_video_frames_png_strip(frames_out, out_strip)
        except Exception as exc:
            return StageExecutionReport(stage_id="stage_2_av_diffusion", status="blocked_dependency", backend_id="native_diffusers_av", artifacts=artifacts, metrics=metrics, error=f"video_encode_unavailable: {type(exc).__name__}: {exc}")

        out_file = out_mp4 if export_format == "mp4" else out_strip
        if n_written <= 0 or not out_file.is_file():
            return StageExecutionReport(stage_id="stage_2_av_diffusion", status="blocked_dependency", backend_id="native_diffusers_av", artifacts=artifacts, metrics=metrics, error="no_video_frames_written")

        artifacts["export_format"] = export_format
        artifacts["output_mp4" if export_format == "mp4" else "output_png_strip"] = str(out_file)
        metrics["frames_written"] = n_written
        metrics["pixels_rendered"] = int(eff_w * eff_h * n_written)
        json.dumps({"artifacts": artifacts, "metrics": metrics}, ensure_ascii=False, allow_nan=False)
        return StageExecutionReport(stage_id="stage_2_av_diffusion", status="executed_in_process", backend_id="native_diffusers_av", artifacts=artifacts, metrics=metrics, error="")
