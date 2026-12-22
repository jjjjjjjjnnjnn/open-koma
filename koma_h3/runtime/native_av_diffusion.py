"""Native in-process Stage 2 diffusers Video DiT executor (zero top-level ML imports).

Targets 8 GB VRAM GPUs via strictly sequential 3-phase staging:
  (a) text encode -> immediately offload/unload text encoder off CUDA
  (b) DiT denoise wired to `FixedScheduleStepCache` (safe default `use_stream=False`)
  (c) tiled VAE decode (`vae.enable_tiling()`) with separate decode peak telemetry

Offline-only discovery: every HF cache probe and diffusers load uses
`local_files_only=True`. Zero HTTP/WebSocket daemon calls. Zero downloads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from koma_h3.contracts import StageExecutionReport
from koma_h3.runtime.native_av_ops import (
    LayerStreamBudgetPlanner,
    MOSAICacheScheduler,
    NativePrefixMaskSchedule,
    SinkFrameRoPEPhaseShift,
)
from koma_h3.runtime.native_vram_stage import (
    NativeExecutionPolicy,
    VRAMStageGuard,
)
from koma_h3.runtime.step_cache import FixedScheduleStepCache, StepCacheConfig

_HF_WAN22_REPOS: tuple[tuple[str, str], ...] = (
    ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "wan22_ti2v_5b"),
    ("QuantStack/Wan2.2-TI2V-5B-GGUF", "wan22_ti2v_5b"),
)

_HF_LTX2_REPOS: tuple[tuple[str, str], ...] = (
    ("Lightricks/LTX-2", "ltx2"),
    ("Lightricks/LTX-Video", "ltx2"),
)

_WAN_KEYWORDS: tuple[str, ...] = ("wan2.2", "wan22", "ti2v", "wan_2", "wan2")
_LTX_KEYWORDS: tuple[str, ...] = ("ltx-2", "ltx2", "ltx_2", "ltx-video", "ltxv")

_DEFAULT_NEGATIVE_PROMPT = (
    "blurry deformed hands, extra fingers, flicker, subtitle text, captions, watermark"
)

_WAN22_TI2V_5B_LATENT_CHANNELS = 48

_VAE_TILING_DEFAULTS: dict[str, int] = {
    "tile_sample_min_height": 256,
    "tile_sample_min_width": 320,
    "tile_sample_stride_height": 192,
    "tile_sample_stride_width": 256,
}


def compute_prompt_pair_cache_key(
    positive_prompt: str,
    negative_prompt: str,
    *,
    encoder_revision: str = "",
    max_length: int = 512,
    dtype: str = "bfloat16",
) -> str:
    """Deterministic SHA-256 cache key for a cleaned `[positive, negative]` prompt pair."""
    payload = {
        "positive": " ".join(str(positive_prompt or "").split()),
        "negative": " ".join(str(negative_prompt or "").split()),
        "encoder_revision": str(encoder_revision or ""),
        "max_length": int(max_length),
        "dtype": str(dtype or "bfloat16"),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_wan22_ti2v_5b_channel_contract(model: Any, vae: Any) -> dict[str, Any]:
    """Verify `vae.config.z_dim == model.config.in_channels == model.config.out_channels == 48`.

    Note: `vae.config.in_channels` is 12 (pixel-unshuffled RGB input) and MUST NOT be
    compared against the 48-channel latent dimension (`z_dim`).
    """
    m_cfg = getattr(model, "config", None) if model is not None else None
    v_cfg = getattr(vae, "config", None) if vae is not None else None
    z_dim = getattr(v_cfg, "z_dim", None) if v_cfg is not None else None
    m_in = getattr(m_cfg, "in_channels", None) if m_cfg is not None else None
    m_out = getattr(m_cfg, "out_channels", None) if m_cfg is not None else None
    v_in = getattr(v_cfg, "in_channels", None) if v_cfg is not None else None

    observed = {
        "vae_z_dim": None if z_dim is None else int(z_dim),
        "vae_in_channels": None if v_in is None else int(v_in),
        "model_in_channels": None if m_in is None else int(m_in),
        "model_out_channels": None if m_out is None else int(m_out),
        "expected_latent_channels": _WAN22_TI2V_5B_LATENT_CHANNELS,
    }
    if z_dim is None or m_in is None or m_out is None:
        return {"status": "skipped_no_config", "ok": True, **observed}

    ok = (
        int(z_dim) == _WAN22_TI2V_5B_LATENT_CHANNELS
        and int(m_in) == _WAN22_TI2V_5B_LATENT_CHANNELS
        and int(m_out) == _WAN22_TI2V_5B_LATENT_CHANNELS
    )
    return {
        "status": "ok" if ok else "mismatch",
        "ok": ok,
        **observed,
    }


def _zero_padded_tokens(embeds: Any, attention_mask: Any) -> Any:
    """Zero embedding positions where `attention_mask == 0` (duck-typed for NumPy/torch)."""
    if embeds is None or attention_mask is None:
        return embeds
    try:
        if hasattr(attention_mask, "unsqueeze"):
            return embeds * attention_mask.unsqueeze(-1).to(embeds.dtype)
        import numpy as np

        mask = np.asarray(attention_mask)
        arr = np.asarray(embeds)
        return arr * mask[..., None].astype(arr.dtype, copy=False)
    except Exception:
        return embeds


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


def _infer_video_family(path_or_name: Path | str) -> str | None:
    low = str(path_or_name or "").lower()
    for token in _WAN_KEYWORDS:
        if token in low:
            return "wan22_ti2v_5b"
    for token in _LTX_KEYWORDS:
        if token in low:
            return "ltx2"
    return None


def _lazy_cuda_empty_cache() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception:
        return


def _strip_subtitles(text: str, forbidden: Sequence[str]) -> str:
    cleaned = str(text or "")
    for line in forbidden:
        s = line.strip()
        if len(s) >= 2 and s in cleaned:
            cleaned = cleaned.replace(s, " ")
    return " ".join(cleaned.split())


def _offload_module(owner: Any, attr_name: str, *, clear_attr: bool = True) -> bool:
    """Move a submodule off CUDA to CPU and optionally release the attribute reference."""
    mod = getattr(owner, attr_name, None)
    if mod is None:
        return False
    to_fn = getattr(mod, "to", None)
    if callable(to_fn):
        try:
            to_fn("cpu")
        except Exception:
            pass
    if clear_attr:
        try:
            setattr(owner, attr_name, None)
        except Exception:
            pass
    return True


def _write_video_frames_mp4(frames: Any, out_mp4: Path, *, fps: float = 24.0) -> int:
    """Encode decoded RGB frames to MP4 lazily via cv2 + ffmpeg (zero top-level imports)."""
    import numpy as np
    from koma_h3._compat.io_utils import find_ffmpeg
    import subprocess

    seq = list(frames)
    if not seq:
        return 0
    arr_list: list[np.ndarray] = []
    for f in seq:
        arr = np.asarray(f)
        if arr.dtype != np.uint8:
            mx = float(np.max(arr)) if arr.size else 0.0
            scaled = arr * 255.0 if mx <= 1.5 else arr
            arr = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
        arr_list.append(arr)
    h, w = int(arr_list[0].shape[0]), int(arr_list[0].shape[1])
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found for MP4 encoding")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg),
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{float(fps):.6f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    with tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fh)
        assert proc.stdin is not None
        try:
            for frame in arr_list:
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
        rc = proc.wait()
        err_fh.seek(0)
        err = err_fh.read()
    if rc != 0 or not out_mp4.is_file():
        raise RuntimeError(f"stage2 encode failed (rc={rc}): {err.decode('utf-8', 'replace')[-400:]}")
    return len(arr_list)


def _supports_kwarg(fn: Any, kw_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == kw_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


class NativeDiffusersAVExecutor:
    """Atomic Stage 2 Video DiT executor running local diffusers models strictly in-process."""

    def __init__(
        self,
        *,
        policy: NativeExecutionPolicy | None = None,
        model_path: Path | str | None = None,
        search_dirs: Sequence[Path | str] | None = None,
        enable_ltx2: bool = False,
        use_stream: bool = False,
        low_cpu_mem_usage: bool = True,
        record_stream: bool = False,
        num_blocks_per_group: int = 1,
        prompt_max_length: int = 512,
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
        self._search_dirs: tuple[Path, ...] = tuple(Path(d) for d in (search_dirs or ()))
        self.enable_ltx2 = bool(enable_ltx2)
        # Safe group-offload defaults (John6666 HF t/194350 #3).
        self.use_stream = bool(use_stream)
        self.low_cpu_mem_usage = bool(low_cpu_mem_usage)
        self.record_stream = bool(record_stream)
        self.num_blocks_per_group = max(1, int(num_blocks_per_group))
        self.prompt_max_length = max(1, int(prompt_max_length))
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
        """Offline-only scan of HF cache (`local_files_only=True`) and local directories."""
        found: list[dict[str, Any]] = []
        seen: set[str] = set()

        repos: list[tuple[str, str]] = list(_HF_WAN22_REPOS)
        if self.enable_ltx2:
            repos.extend(_HF_LTX2_REPOS)

        if _module_available("huggingface_hub"):
            try:
                import huggingface_hub  # type: ignore[import-not-found]

                snap_fn = getattr(huggingface_hub, "snapshot_download", None)
                if callable(snap_fn):
                    for repo_id, family in repos:
                        try:
                            cached = snap_fn(repo_id, local_files_only=True)
                        except Exception:
                            continue
                        if not cached:
                            continue
                        p = Path(str(cached))
                        key = str(p.resolve()) if p.exists() else str(p)
                        if key in seen:
                            continue
                        seen.add(key)
                        found.append({
                            "path": str(p),
                            "family": family,
                            "repo_id": repo_id,
                            "source": "hf_cache",
                            "format": "diffusers_dir",
                            "local_files_only": True,
                        })
            except Exception:
                pass

        dirs_to_scan: list[Path] = list(self._search_dirs)
        if search_dirs is not None:
            dirs_to_scan.extend(Path(d) for d in search_dirs)
        for root in dirs_to_scan:
            if not root.is_dir():
                continue
            try:
                entries = sorted(root.rglob("*"), key=lambda item: str(item).lower())
            except OSError:
                continue
            for item in entries:
                if not item.is_file():
                    continue
                suffix = item.suffix.lower()
                if suffix not in (".gguf", ".safetensors"):
                    continue
                family = _infer_video_family(item.name)
                if family is None:
                    continue
                if family == "ltx2" and not self.enable_ltx2:
                    continue
                key = str(item.resolve())
                if key in seen:
                    continue
                seen.add(key)
                found.append({
                    "path": str(item),
                    "family": family,
                    "source": "local_dir",
                    "format": suffix.lstrip("."),
                    "local_files_only": True,
                })

        return found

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
        layer_plan = LayerStreamBudgetPlanner.plan_layer_streaming(
            vram_budget_mib=self.policy.vram_budget_mib
        )
        cuda_kernels = LayerStreamBudgetPlanner.probe_native_cuda_kernels()
        prefix_plans: list[dict[str, Any]] = []
        rope_plans: list[dict[str, Any]] = []
        mosaic_plans: list[dict[str, Any]] = []
        for idx, blk in enumerate(blocks):
            fc = max(1, int(getattr(blk, "frame_count", 25) or 25))
            fps = max(1, int(getattr(blk, "fps", 24) or 24))
            ov = min(39, max(0, fc - 1))
            prefix_plans.append(
                NativePrefixMaskSchedule.build_prefix_mask(
                    total_frames=fc,
                    overlap_frames=ov,
                    fps=fps,
                )
            )
            rope_plans.append(
                SinkFrameRoPEPhaseShift.compute_block_phase_offsets(
                    block_index=idx,
                    frames_per_block=fc,
                    overlap_frames=ov,
                )
            )
            mosaic_plans.append(
                MOSAICacheScheduler.compute_cache_schedule(
                    steps=steps,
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

    def _load_diffusers_pipeline(
        self,
        resolved_path: Path,
        family: str,
        torch_mod: Any,
    ) -> tuple[Any, str]:
        import diffusers  # type: ignore[import-not-found]

        if family == "ltx2":
            if not self.enable_ltx2:
                return None, "ltx2_opt_in_required"
            pipe_candidates = ("LTX2ImageToVideoPipeline",)
        else:
            pipe_candidates = ("Wan22ImageToVideoModularPipeline", "WanImageToVideoPipeline")

        pipe_cls = None
        pipe_name = ""
        for cand in pipe_candidates:
            cls_obj = getattr(diffusers, cand, None)
            if cls_obj is not None:
                pipe_cls = cls_obj
                pipe_name = cand
                break
        if pipe_cls is None:
            return None, f"missing_pipeline_class: {'|'.join(pipe_candidates)}"

        cuda_ok = bool(getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
        dtype = torch_mod.bfloat16 if cuda_ok else torch_mod.float32
        suffix = resolved_path.suffix.lower()

        if suffix == ".gguf":
            qcfg_cls = getattr(diffusers, "GGUFQuantizationConfig", None)
            from_single = getattr(pipe_cls, "from_single_file", None)
            if qcfg_cls is None or not callable(from_single):
                return None, f"gguf_loading_unsupported_for: {pipe_name}"
            qcfg = qcfg_cls(compute_dtype=dtype)
            pipe = from_single(
                str(resolved_path),
                quantization_config=qcfg,
                torch_dtype=dtype,
                local_files_only=True,
            )
            return pipe, ""
        if suffix == ".safetensors":
            from_single = getattr(pipe_cls, "from_single_file", None)
            if not callable(from_single):
                return None, f"single_file_loading_unsupported_for: {pipe_name}"
            pipe = from_single(
                str(resolved_path),
                torch_dtype=dtype,
                local_files_only=True,
            )
            return pipe, ""

        pipe = pipe_cls.from_pretrained(
            str(resolved_path),
            torch_dtype=dtype,
            local_files_only=True,
        )
        return pipe, ""

    def execute_diffusion(
        self,
        ir: Any,
        *,
        keyframe_report: StageExecutionReport | None = None,
        out_dir: Path | None = None,
        dry_run: bool = True,
        model_path: Path | str | None = None,
        use_stream: bool | None = None,
    ) -> StageExecutionReport:
        raw_model: Path | str | None = model_path if model_path is not None else self._model_path
        if raw_model is not None:
            self.policy.assert_no_external_url(str(raw_model))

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
            else StepCacheConfig(
                every=2,
                keep_first_steps=min(2, eff_steps),
                keep_last_steps=min(2, eff_steps),
                total_steps=eff_steps,
            )
        )
        base_artifacts: dict[str, Any] = {
            **plans,
            "compiled_prompt": prompt,
            "negative_prompt": neg_prompt,
            "keyframe_input_path": keyframe_path,
            "discovered_models": discovered,
            "step_cache_config": cache_cfg.to_dict(),
            "expert_switch_step": self.expert_switch_step,
            "post_switch_warmup_steps": self.post_switch_warmup_steps,
        }

        if dry_run:
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="plan_only",
                backend_id="native_diffusers_av",
                artifacts=base_artifacts,
                metrics={
                    "block_count": len(blocks),
                    "pixels_rendered": 0,
                    "use_stream": eff_use_stream,
                    "enable_ltx2": self.enable_ltx2,
                    "local_files_only": True,
                    "zero_http_daemons": True,
                },
                error="",
            )

        resolved_path: Path | None
        if raw_model is not None:
            resolved_path = Path(raw_model)
        elif discovered:
            resolved_path = Path(str(discovered[0]["path"]))
        else:
            resolved_path = None

        family = _infer_video_family(resolved_path) if resolved_path is not None else "wan22_ti2v_5b"
        family = family or "wan22_ti2v_5b"
        if family == "ltx2" and not self.enable_ltx2:
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=base_artifacts,
                metrics={
                    "block_count": len(blocks),
                    "pixels_rendered": 0,
                    "use_stream": eff_use_stream,
                    "zero_http_daemons": True,
                },
                error="ltx2_opt_in_required",
            )

        torch_mod: Any = None
        pipe: Any = None
        if self._pipeline_factory is None:
            missing = [dep for dep in ("torch", "diffusers") if not _module_available(dep)]
            if missing:
                return StageExecutionReport(
                    stage_id="stage_2_av_diffusion",
                    status="blocked_dependency",
                    backend_id="native_diffusers_av",
                    artifacts=base_artifacts,
                    metrics={
                        "block_count": len(blocks),
                        "pixels_rendered": 0,
                        "use_stream": eff_use_stream,
                        "zero_http_daemons": True,
                    },
                    error=f"missing_dependency: {', '.join(missing)}",
                )
            if resolved_path is None or not resolved_path.exists():
                err = (
                    f"model_path_not_found: {resolved_path}"
                    if resolved_path is not None
                    else "no_local_video_model_found"
                )
                return StageExecutionReport(
                    stage_id="stage_2_av_diffusion",
                    status="blocked_dependency",
                    backend_id="native_diffusers_av",
                    artifacts=base_artifacts,
                    metrics={
                        "block_count": len(blocks),
                        "pixels_rendered": 0,
                        "use_stream": eff_use_stream,
                        "zero_http_daemons": True,
                    },
                    error=err,
                )

        sub_guard = VRAMStageGuard(
            policy=self.policy,
            vram_probe_fn=self._vram_probe_fn,
            rss_probe_fn=self._rss_probe_fn,
            device_used_probe_fn=self._device_used_probe_fn,
            private_bytes_probe_fn=self._private_bytes_probe_fn,
        )
        step_cache = FixedScheduleStepCache(
            cache_cfg,
            expert_switch_step=self.expert_switch_step,
            post_switch_warmup_steps=self.post_switch_warmup_steps,
        )
        out_root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="koma_av_"))
        out_root.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_root / "stage2_av.mp4"

        encoder_rev = str(resolved_path.name) if resolved_path is not None else family
        prompt_dtype = "bfloat16"
        prompt_pair_cache_key = compute_prompt_pair_cache_key(
            prompt,
            neg_prompt,
            encoder_revision=encoder_rev,
            max_length=self.prompt_max_length,
            dtype=prompt_dtype,
        )

        encoded_state: dict[str, Any] = {
            "prompt_embeds": None,
            "negative_prompt_embeds": None,
            "text_encoder_unloaded": False,
            "prompt_pair_batched": False,
            "prompt_pair_cache_key": prompt_pair_cache_key,
            "prompt_max_length": self.prompt_max_length,
        }
        denoise_state: dict[str, Any] = {
            "latents": None,
            "frames": None,
            "group_offload_kwargs": None,
            "vae_parked_on_cpu": False,
            "channel_contract": {"status": "skipped_non_wan", "ok": True},
        }
        decode_state: dict[str, Any] = {
            "tiling_enabled": False,
            "tiling_kwargs": {},
            "vae_moved_to_cuda": False,
            "decode_mode": "none",
            "frames": None,
        }

        try:
            if self._pipeline_factory is not None:
                pipe = self._pipeline_factory(
                    model_path=str(resolved_path) if resolved_path is not None else "",
                    family=family,
                    local_files_only=True,
                )
            else:
                import torch as _torch  # type: ignore[import-not-found]

                torch_mod = _torch
                assert resolved_path is not None
                pipe, load_err = self._load_diffusers_pipeline(resolved_path, family, torch_mod)
                if pipe is None:
                    return StageExecutionReport(
                        stage_id="stage_2_av_diffusion",
                        status="blocked_dependency",
                        backend_id="native_diffusers_av",
                        artifacts=base_artifacts,
                        metrics={
                            "block_count": len(blocks),
                            "pixels_rendered": 0,
                            "use_stream": eff_use_stream,
                            "zero_http_daemons": True,
                        },
                        error=load_err or "diffusers_video_pipeline_unavailable",
                    )

            cuda_ok = bool(torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available())
            model_obj = getattr(pipe, "transformer", None) or getattr(pipe, "model", None)
            vae_obj = getattr(pipe, "vae", None)

            # Verify Wan2.2-TI2V-5B 48-channel contract (`vae.config.z_dim == model.config.in/out == 48`).
            if family == "wan22_ti2v_5b":
                ch_check = verify_wan22_ti2v_5b_channel_contract(model_obj, vae_obj)
                denoise_state["channel_contract"] = ch_check
                if not ch_check["ok"]:
                    return StageExecutionReport(
                        stage_id="stage_2_av_diffusion",
                        status="blocked_dependency",
                        backend_id="native_diffusers_av",
                        artifacts={**base_artifacts, "channel_contract": ch_check},
                        metrics={
                            "block_count": len(blocks),
                            "pixels_rendered": 0,
                            "use_stream": eff_use_stream,
                            "zero_http_daemons": True,
                        },
                        error=(
                            "wan22_channel_contract_mismatch: "
                            f"z_dim={ch_check['vae_z_dim']}, "
                            f"model_in={ch_check['model_in_channels']}, "
                            f"model_out={ch_check['model_out_channels']}"
                        ),
                    )

            # Sub-stage (a): CPU UMT5 prompt-pair encoding ([pos, neg], padded 512, mask-zeroed)
            # and immediately release text encoder before loading/running DiT.
            def _unload_text_encoder() -> None:
                unloaded = _offload_module(pipe, "text_encoder", clear_attr=True)
                _offload_module(pipe, "text_encoder_2", clear_attr=True)
                _offload_module(pipe, "tokenizer", clear_attr=False)
                encoded_state["text_encoder_unloaded"] = unloaded

            with sub_guard.stage(
                "stage_2a_text_encode",
                f"{family}_text_encoder",
                unload_fn=_unload_text_encoder,
            ):
                sub_guard.note_op("encode_prompt_cpu_pair")
                # Keep UMT5 text encoder on CPU during encoding.
                _offload_module(pipe, "text_encoder", clear_attr=False)
                _offload_module(pipe, "text_encoder_2", clear_attr=False)
                sub_guard.record_planner_decision(
                    stage="stage_2a_text_encode",
                    padded_shape=(2, self.prompt_max_length),
                    input_dtype=prompt_dtype,
                    planner_free_bytes=int(self.policy.vram_budget_mib * 1024 * 1024),
                    extra_reserved_bytes=0,
                    working_bytes=0,
                    slice_bytes=0,
                    groups_requested=1,
                    groups_selected=1,
                    head_frames=eff_frames,
                    cache_offload=True,
                    cache_compiled=False,
                    actual_call_lengths=(len(prompt), len(neg_prompt)),
                )
                encode_fn = getattr(pipe, "encode_prompt", None)
                if callable(encode_fn):
                    enc_kwargs: dict[str, Any] = {}
                    if _supports_kwarg(encode_fn, "max_sequence_length"):
                        enc_kwargs["max_sequence_length"] = self.prompt_max_length
                    elif _supports_kwarg(encode_fn, "max_length"):
                        enc_kwargs["max_length"] = self.prompt_max_length
                    if _supports_kwarg(encode_fn, "padding"):
                        enc_kwargs["padding"] = "max_length"
                    if _supports_kwarg(encode_fn, "device"):
                        enc_kwargs["device"] = "cpu"
                    if _supports_kwarg(encode_fn, "negative_prompt"):
                        enc_kwargs["prompt"] = prompt
                        enc_kwargs["negative_prompt"] = neg_prompt
                    else:
                        enc_kwargs["prompt"] = [prompt, neg_prompt]
                        encoded_state["prompt_pair_batched"] = True
                    enc_out = encode_fn(**enc_kwargs)
                    if isinstance(enc_out, Mapping):
                        pos_e = enc_out.get("prompt_embeds")
                        attn_m = enc_out.get("attention_mask")
                        pos_e = _zero_padded_tokens(pos_e, attn_m)
                        encoded_state["prompt_embeds"] = pos_e
                        encoded_state["negative_prompt_embeds"] = enc_out.get("negative_prompt_embeds")
                    elif isinstance(enc_out, tuple) and len(enc_out) >= 2:
                        first_e, second_e = enc_out[0], enc_out[1]
                        if len(enc_out) >= 3:
                            first_e = _zero_padded_tokens(first_e, enc_out[2])
                        encoded_state["prompt_embeds"] = first_e
                        encoded_state["negative_prompt_embeds"] = second_e
                    else:
                        encoded_state["prompt_embeds"] = enc_out

            # Sub-stage (b): Keep VAE parked on CPU, register block-level group offload (NEVER pipe.to("cuda")),
            # and run DiT denoise wired to FixedScheduleStepCache.
            layer_plan = plans["layer_stream_plan"]

            def _unload_dit() -> None:
                _offload_module(pipe, "transformer", clear_attr=False)
                if getattr(pipe, "model", None) is not None:
                    _offload_module(pipe, "model", clear_attr=False)

            with sub_guard.stage(
                "stage_2b_dit_denoise",
                f"{family}_dit",
                unload_fn=_unload_dit,
            ):
                sub_guard.note_op("dit_denoise")
                # Park VAE on CPU throughout denoising to reserve 8 GB VRAM for DiT blocks.
                if _offload_module(pipe, "vae", clear_attr=False):
                    denoise_state["vae_parked_on_cpu"] = True
                sub_guard.record_planner_decision(
                    stage="stage_2b_dit_denoise",
                    padded_shape=(1, eff_frames, eff_h, eff_w),
                    input_dtype="bfloat16",
                    planner_free_bytes=int(self.policy.vram_budget_mib * 1024 * 1024),
                    extra_reserved_bytes=int(layer_plan["activation_reserve_mib"] * 1024 * 1024),
                    working_bytes=int(layer_plan["peak_vram_est_mib"] * 1024 * 1024),
                    slice_bytes=int(layer_plan["block_bytes_mib"] * 1024 * 1024),
                    groups_requested=int(layer_plan["total_blocks"]),
                    groups_selected=int(layer_plan["resident_blocks"]),
                    head_frames=eff_frames,
                    cache_offload=eff_use_stream or self.low_cpu_mem_usage,
                    cache_compiled=False,
                    actual_call_lengths=(eff_steps,),
                )
                model_obj = getattr(pipe, "transformer", None) or getattr(pipe, "model", None)
                group_offload_fn = getattr(model_obj, "enable_group_offload", None) if model_obj is not None else None
                if callable(group_offload_fn):
                    go_kwargs: dict[str, Any] = {
                        "onload_device": "cuda",
                        "offload_device": "cpu",
                        "offload_type": "block_level",
                        "num_blocks_per_group": self.num_blocks_per_group,
                        "use_stream": eff_use_stream,
                        "low_cpu_mem_usage": self.low_cpu_mem_usage,
                        "record_stream": self.record_stream,
                    }
                    group_offload_fn(**go_kwargs)
                    denoise_state["group_offload_kwargs"] = go_kwargs
                elif eff_use_stream and hasattr(pipe, "enable_sequential_cpu_offload"):
                    pipe.enable_sequential_cpu_offload()
                elif hasattr(pipe, "enable_model_cpu_offload"):
                    pipe.enable_model_cpu_offload()

                denoise_step_fn = getattr(pipe, "denoise_step", None)
                if callable(denoise_step_fn):
                    latents: Any = getattr(pipe, "initial_latents", None)
                    for s_idx in range(eff_steps):
                        latents = step_cache.step(
                            s_idx,
                            lambda h, _s=s_idx: denoise_step_fn(
                                _s,
                                h,
                                prompt_embeds=encoded_state["prompt_embeds"],
                                negative_prompt_embeds=encoded_state["negative_prompt_embeds"],
                            ),
                            latents,
                            branch="cond",
                        )
                    denoise_state["latents"] = latents
                else:
                    transformer = getattr(pipe, "transformer", None)
                    orig_forward = getattr(transformer, "forward", None) if transformer is not None else None
                    step_counter = {"idx": 0}
                    if callable(orig_forward):
                        def _cached_forward(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
                            cur_idx = step_counter["idx"]
                            step_counter["idx"] += 1
                            br = str(kwargs.pop("cfg_branch", "cond"))
                            return step_cache.step(
                                cur_idx,
                                lambda h: orig_forward(h, *args, **kwargs),
                                hidden_states,
                                branch=br,
                            )

                        setattr(transformer, "forward", _cached_forward)
                    try:
                        call_kwargs: dict[str, Any] = {
                            "num_inference_steps": eff_steps,
                            "num_frames": eff_frames,
                            "width": eff_w,
                            "height": eff_h,
                        }
                        if encoded_state["prompt_embeds"] is not None and _supports_kwarg(pipe, "prompt_embeds"):
                            call_kwargs["prompt_embeds"] = encoded_state["prompt_embeds"]
                            if encoded_state["negative_prompt_embeds"] is not None and _supports_kwarg(pipe, "negative_prompt_embeds"):
                                call_kwargs["negative_prompt_embeds"] = encoded_state["negative_prompt_embeds"]
                        else:
                            call_kwargs["prompt"] = prompt
                            if _supports_kwarg(pipe, "negative_prompt"):
                                call_kwargs["negative_prompt"] = neg_prompt
                        if _supports_kwarg(pipe, "output_type"):
                            call_kwargs["output_type"] = "latent"
                        pipe_out = pipe(**call_kwargs)
                        frames_maybe = getattr(pipe_out, "frames", None)
                        if hasattr(pipe_out, "latents"):
                            denoise_state["latents"] = pipe_out.latents
                        elif frames_maybe is not None:
                            denoise_state["frames"] = frames_maybe[0] if (isinstance(frames_maybe, list) and frames_maybe and isinstance(frames_maybe[0], list)) else frames_maybe
                        else:
                            denoise_state["latents"] = pipe_out
                    finally:
                        if callable(orig_forward) and transformer is not None:
                            setattr(transformer, "forward", orig_forward)

            # Sub-stage (c): Move VAE to CUDA ONLY here with explicit spatial tiling.
            with sub_guard.stage("stage_2c_vae_decode", f"{family}_vae"):
                sub_guard.note_op("vae_decode")
                vae = getattr(pipe, "vae", None)
                if vae is not None:
                    if hasattr(vae, "enable_tiling"):
                        tile_fn = vae.enable_tiling
                        if all(_supports_kwarg(tile_fn, k) for k in _VAE_TILING_DEFAULTS):
                            tile_fn(**_VAE_TILING_DEFAULTS)
                            decode_state["tiling_kwargs"] = dict(_VAE_TILING_DEFAULTS)
                        else:
                            tile_fn()
                            decode_state["tiling_kwargs"] = {}
                        decode_state["tiling_enabled"] = True
                    vae_to = getattr(vae, "to", None)
                    if callable(vae_to) and (cuda_ok or torch_mod is None):
                        vae_to("cuda")
                        decode_state["vae_moved_to_cuda"] = True
                sub_guard.record_planner_decision(
                    stage="stage_2c_vae_decode",
                    padded_shape=(1, eff_frames, eff_h, eff_w),
                    input_dtype="float32",
                    planner_free_bytes=int(self.policy.vram_budget_mib * 1024 * 1024),
                    extra_reserved_bytes=0,
                    working_bytes=int(eff_w * eff_h * 4 * max(1, min(eff_frames, 8))),
                    slice_bytes=int(320 * 256 * 4),
                    groups_requested=1,
                    groups_selected=1,
                    head_frames=eff_frames,
                    cache_offload=False,
                    cache_compiled=False,
                    actual_call_lengths=(eff_frames,),
                )
                if denoise_state["latents"] is not None and vae is not None and callable(getattr(vae, "decode", None)):
                    dec_out = vae.decode(denoise_state["latents"])
                    decode_state["frames"] = getattr(dec_out, "sample", dec_out)
                    decode_state["decode_mode"] = "tiled_vae_decode"
                elif denoise_state["frames"] is not None:
                    decode_state["frames"] = denoise_state["frames"]
                    decode_state["decode_mode"] = "pipeline_integrated"
                else:
                    decode_state["frames"] = None
                    decode_state["decode_mode"] = "no_frames_emitted"
        finally:
            if pipe is not None:
                del pipe
            gc.collect()
            _lazy_cuda_empty_cache()

        sub_telemetry = [r.to_dict() for r in sub_guard.records]
        planner_decisions = [d.to_dict() for d in sub_guard.planner_decisions]
        step_tel = step_cache.telemetry()
        decode_peak_mib = next(
            (r["vram_peak_mib"] for r in sub_telemetry if r["stage_name"] == "stage_2c_vae_decode"),
            None,
        )
        handoff_rss_mib = next(
            (r["host_rss_after_unload_mib"] for r in sub_telemetry if r["stage_name"] == "stage_2a_text_encode"),
            None,
        )

        artifacts: dict[str, Any] = {
            **base_artifacts,
            "sub_stages": sub_telemetry,
            "planner_decisions": planner_decisions,
            "step_cache_telemetry": step_tel,
            "text_encoder_unloaded": bool(encoded_state["text_encoder_unloaded"]),
            "prompt_pair_cache_key": str(encoded_state["prompt_pair_cache_key"]),
            "prompt_pair_batched": bool(encoded_state["prompt_pair_batched"]),
            "prompt_max_length": int(encoded_state["prompt_max_length"]),
            "text_encode_handoff_rss_mib": handoff_rss_mib,
            "channel_contract": denoise_state["channel_contract"],
            "group_offload_kwargs": denoise_state["group_offload_kwargs"],
            "vae_parked_on_cpu_during_denoise": bool(denoise_state["vae_parked_on_cpu"]),
            "vae_moved_to_cuda_for_decode": bool(decode_state["vae_moved_to_cuda"]),
            "vae_tiling_enabled": bool(decode_state["tiling_enabled"]),
            "vae_tiling_kwargs": dict(decode_state["tiling_kwargs"]),
            "decode_mode": str(decode_state["decode_mode"]),
        }
        metrics: dict[str, Any] = {
            "block_count": len(blocks),
            "use_stream": eff_use_stream,
            "low_cpu_mem_usage": self.low_cpu_mem_usage,
            "record_stream": self.record_stream,
            "enable_ltx2": self.enable_ltx2,
            "local_files_only": True,
            "zero_http_daemons": True,
            "vae_decode_peak_mib": decode_peak_mib,
            "text_encode_handoff_rss_mib": handoff_rss_mib,
            "step_cache_events": step_tel["cache_events"],
            "pixels_rendered": 0,
            "frames_written": 0,
        }

        frames_out = decode_state["frames"]
        if frames_out is None:
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=artifacts,
                metrics=metrics,
                error="no_video_frames_decoded",
            )

        try:
            if self._video_writer_fn is not None:
                n_written = int(self._video_writer_fn(frames_out, out_mp4, fps=eff_fps))
            else:
                n_written = _write_video_frames_mp4(frames_out, out_mp4, fps=eff_fps)
        except Exception as exc:
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=artifacts,
                metrics=metrics,
                error=f"video_encode_unavailable: {type(exc).__name__}: {exc}",
            )

        if n_written <= 0 or not out_mp4.is_file():
            return StageExecutionReport(
                stage_id="stage_2_av_diffusion",
                status="blocked_dependency",
                backend_id="native_diffusers_av",
                artifacts=artifacts,
                metrics=metrics,
                error="no_video_frames_written",
            )

        artifacts["output_mp4"] = str(out_mp4)
        metrics["frames_written"] = n_written
        metrics["pixels_rendered"] = int(eff_w * eff_h * n_written)
        json.dumps({"artifacts": artifacts, "metrics": metrics}, ensure_ascii=False, allow_nan=False)
        return StageExecutionReport(
            stage_id="stage_2_av_diffusion",
            status="executed_in_process",
            backend_id="native_diffusers_av",
            artifacts=artifacts,
            metrics=metrics,
            error="",
        )


__all__ = [
    "NativeDiffusersAVExecutor",
    "compute_prompt_pair_cache_key",
    "verify_wan22_ti2v_5b_channel_contract",
]
