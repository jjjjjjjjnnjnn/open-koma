"""Sequential Stage 2a/2b/2c execution helpers with ND-03-safe offload visibility."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
import logging
from pathlib import Path
import sys
from typing import Any

from koma_h3.runtime.av_diffusion.media import _unwrap_video_frames
from koma_h3.runtime.av_diffusion.proxy import _StepCacheTransformerProxy
from koma_h3.runtime.av_diffusion.utils import (
    _VAE_TILING_DEFAULTS,
    _WAN22_TI2V_5B_LATENT_CHANNELS,
    _lazy_cuda_empty_cache,
    _offload_module,
    _save_prompt_pair_cache_atomic,
    _supports_kwarg,
    _zero_padded_tokens,
    check_module_available,
    resolve_configured_dtype_name,
)
from koma_h3.runtime.native_vram_stage import VRAMStageGuard

logger = logging.getLogger(__name__)


def _unload_dit_module(
    pipe: Any,
    step_cache: Any,
    encoded_state: dict[str, Any],
    denoise_state: dict[str, Any],
    offload_errors: list[dict[str, str]],
) -> None:
    """Release DiT caches, remove offload hooks, move off CUDA, and surface any errors."""
    step_cache.release_tensors()
    encoded_state["prompt_embeds"] = None
    encoded_state["negative_prompt_embeds"] = None
    group_offloaded = denoise_state.get("group_offload_kwargs") is not None
    remove_hook = None
    if group_offloaded and check_module_available("accelerate"):
        try:
            from accelerate.hooks import remove_hook_from_module  # type: ignore[import-not-found]

            remove_hook = remove_hook_from_module
        except Exception as exc:
            logger.warning("Failed to import accelerate.hooks.remove_hook_from_module: %s", exc)
            offload_errors.append({"module": "accelerate", "op": "import_remove_hook", "error": f"{type(exc).__name__}: {exc}"})

    stage_errors: list[dict[str, str]] = []
    for attr_name in ("transformer", "model"):
        mod = getattr(pipe, attr_name, None)
        if mod is None:
            continue
        hooks_removed = False
        if callable(remove_hook):
            try:
                remove_hook(mod, recurse=True)
                hooks_removed = True
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                logger.warning("Hook removal failed for %s: %s", attr_name, msg)
                entry = {"module": attr_name, "op": "remove_hook", "error": msg}
                stage_errors.append(entry)
                offload_errors.append(entry)
        if (not group_offloaded) or hooks_removed:
            to_fn = getattr(mod, "to", None)
            if callable(to_fn):
                try:
                    to_fn("cpu")
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    logger.error("VRAM offload failed for %s.to('cpu'): %s", attr_name, msg)
                    entry = {"module": attr_name, "op": "to_cpu", "error": msg}
                    stage_errors.append(entry)
                    offload_errors.append(entry)
        try:
            setattr(pipe, attr_name, None)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            logger.error("Clearing %s reference failed during DiT unload: %s", attr_name, msg)
            entry = {"module": attr_name, "op": "clear_attr", "error": msg}
            stage_errors.append(entry)
            offload_errors.append(entry)
    if stage_errors:
        joined = "; ".join(f"{e['module']}.{e['op']}: {e['error']}" for e in stage_errors)
        raise RuntimeError(f"DiT offload failure: {joined}")


def run_stage_2a_text_encode(
    sub_guard: VRAMStageGuard,
    pipe: Any,
    *,
    family: str,
    prompt: str,
    neg_prompt: str,
    prompt_max_length: int,
    prompt_dtype: str,
    prompt_cache_hit: bool,
    prompt_cache_file: Path | None,
    torch_mod: Any,
    vram_budget_mib: int,
    eff_frames: int,
    encoded_state: dict[str, Any],
    offload_errors: list[dict[str, str]],
) -> None:
    """Sub-stage 2a: CPU prompt-pair encoding with explicit offload error surfacing."""

    def _unload_text_encoder() -> None:
        before = len(offload_errors)
        unloaded_1 = _offload_module(pipe, "text_encoder", clear_attr=True, errors=offload_errors)
        _offload_module(pipe, "text_encoder_2", clear_attr=True, errors=offload_errors)
        _offload_module(pipe, "tokenizer", clear_attr=False, errors=offload_errors)
        encoded_state["text_encoder_unloaded"] = bool(unloaded_1 or prompt_cache_hit)
        if len(offload_errors) > before:
            new_errs = offload_errors[before:]
            joined = "; ".join(f"{e['module']}.{e['op']}: {e['error']}" for e in new_errs)
            raise RuntimeError(f"Text encoder offload failure: {joined}")

    with sub_guard.stage("stage_2a_text_encode", f"{family}_text_encoder", unload_fn=_unload_text_encoder):
        if prompt_cache_hit:
            sub_guard.note_op("prompt_pair_cache_hit")
        else:
            sub_guard.note_op("encode_prompt_cpu_pair")
            _offload_module(pipe, "text_encoder", clear_attr=False, errors=offload_errors)
            _offload_module(pipe, "text_encoder_2", clear_attr=False, errors=offload_errors)
        sub_guard.record_planner_decision(
            stage="stage_2a_text_encode",
            padded_shape=(2, prompt_max_length),
            input_dtype=prompt_dtype,
            planner_free_bytes=int(vram_budget_mib * 1024 * 1024),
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
        if (not prompt_cache_hit) and callable(encode_fn):
            enc_kwargs: dict[str, Any] = {}
            if _supports_kwarg(encode_fn, "max_sequence_length"):
                enc_kwargs["max_sequence_length"] = prompt_max_length
            elif _supports_kwarg(encode_fn, "max_length"):
                enc_kwargs["max_length"] = prompt_max_length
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
                pos_e = _zero_padded_tokens(enc_out.get("prompt_embeds"), enc_out.get("attention_mask"))
                encoded_state["prompt_embeds"] = pos_e
                encoded_state["negative_prompt_embeds"] = enc_out.get("negative_prompt_embeds")
            elif isinstance(enc_out, tuple) and len(enc_out) >= 2:
                first_e = _zero_padded_tokens(enc_out[0], enc_out[2]) if len(enc_out) >= 3 else enc_out[0]
                encoded_state["prompt_embeds"] = first_e
                encoded_state["negative_prompt_embeds"] = enc_out[1]
            else:
                encoded_state["prompt_embeds"] = enc_out
            if prompt_cache_file is not None and encoded_state["prompt_embeds"] is not None:
                save_torch = torch_mod if torch_mod is not None else sys.modules.get("torch")
                if save_torch is None and check_module_available("torch"):
                    import torch as _save_torch  # type: ignore[import-not-found]

                    save_torch = _save_torch
                _save_prompt_pair_cache_atomic(
                    prompt_cache_file,
                    encoded_state["prompt_embeds"],
                    encoded_state["negative_prompt_embeds"],
                    save_torch,
                )


def run_stage_2b_dit_denoise(
    sub_guard: VRAMStageGuard,
    pipe: Any,
    step_cache: Any,
    *,
    family: str,
    prompt: str,
    neg_prompt: str,
    init_img_path: Path | None,
    layer_plan: dict[str, Any],
    vram_budget_mib: int,
    eff_steps: int,
    eff_frames: int,
    eff_w: int,
    eff_h: int,
    eff_use_stream: bool,
    low_cpu_mem_usage: bool,
    record_stream: bool,
    num_blocks_per_group: int,
    encoded_state: dict[str, Any],
    denoise_state: dict[str, Any],
    offload_errors: list[dict[str, str]],
) -> None:
    """Sub-stage 2b: DiT denoising with CPU-parked VAE and I2V borrow wrapper."""

    def _unload_dit() -> None:
        _unload_dit_module(pipe, step_cache, encoded_state, denoise_state, offload_errors)

    with sub_guard.stage("stage_2b_dit_denoise", f"{family}_dit", unload_fn=_unload_dit):
        sub_guard.note_op("dit_denoise")
        if _offload_module(pipe, "vae", clear_attr=False, errors=offload_errors):
            denoise_state["vae_parked_on_cpu"] = True
        sub_guard.record_planner_decision(
            stage="stage_2b_dit_denoise",
            padded_shape=(1, eff_frames, eff_h, eff_w),
            input_dtype="bfloat16",
            planner_free_bytes=int(vram_budget_mib * 1024 * 1024),
            extra_reserved_bytes=int(layer_plan["activation_reserve_mib"] * 1024 * 1024),
            working_bytes=int(layer_plan["peak_vram_est_mib"] * 1024 * 1024),
            slice_bytes=int(layer_plan["block_bytes_mib"] * 1024 * 1024),
            groups_requested=int(layer_plan["total_blocks"]),
            groups_selected=int(layer_plan["resident_blocks"]),
            head_frames=eff_frames,
            cache_offload=eff_use_stream or low_cpu_mem_usage,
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
                "num_blocks_per_group": num_blocks_per_group,
                "use_stream": eff_use_stream,
                "low_cpu_mem_usage": low_cpu_mem_usage,
                "record_stream": record_stream,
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
            return

        orig_transformer = getattr(pipe, "transformer", None)
        orig_pipe_cls = type(pipe)
        orig_exec_device = None
        pipe_cls_swapped = False
        proxy_installed = False
        if orig_transformer is not None:
            try:
                orig_exec_device = getattr(pipe, "_execution_device", None)
            except Exception as exc:
                logger.debug("Reading pipe._execution_device failed: %s", exc)
                orig_exec_device = None
            setattr(pipe, "transformer", _StepCacheTransformerProxy(orig_transformer, step_cache))
            proxy_installed = True
            if orig_exec_device is not None and isinstance(getattr(orig_pipe_cls, "_execution_device", None), property):
                _pinned_dev = orig_exec_device

                class _PinnedExecDevicePipe(orig_pipe_cls):  # type: ignore[misc,valid-type]
                    @property
                    def _execution_device(self) -> Any:
                        return _pinned_dev

                _PinnedExecDevicePipe.__name__ = orig_pipe_cls.__name__
                _PinnedExecDevicePipe.__qualname__ = orig_pipe_cls.__qualname__
                pipe.__class__ = _PinnedExecDevicePipe
                pipe_cls_swapped = True

        vae_encode_patched: Any = None
        try:
            call_kwargs: dict[str, Any] = {
                "num_inference_steps": eff_steps,
                "num_frames": eff_frames,
                "width": eff_w,
                "height": eff_h,
            }
            if init_img_path is not None:
                from PIL import Image  # type: ignore[import-not-found]

                with Image.open(init_img_path) as _init_im:
                    call_kwargs["image"] = _init_im.convert("RGB")
                # Preserve VAE borrow wrapper: borrow input device for init encode, then re-park on CPU.
                _vae_enc = getattr(pipe, "vae", None)
                _orig_enc = getattr(_vae_enc, "encode", None) if _vae_enc is not None else None
                if callable(_orig_enc) and callable(getattr(_vae_enc, "to", None)):

                    def _encode_on_input_device(x: Any, *e_args: Any, **e_kwargs: Any) -> Any:
                        tgt = getattr(x, "device", None)
                        moved = False
                        if tgt is not None and str(tgt) != "cpu":
                            _vae_enc.to(tgt)
                            moved = True
                        try:
                            return _orig_enc(x, *e_args, **e_kwargs)
                        finally:
                            if moved:
                                _vae_enc.to("cpu")
                                _lazy_cuda_empty_cache()

                    try:
                        setattr(_vae_enc, "encode", _encode_on_input_device)
                        vae_encode_patched = _vae_enc
                    except Exception as exc:
                        logger.warning("Could not install temporary VAE borrow wrapper: %s", exc)
                        offload_errors.append({"module": "vae", "op": "borrow_wrapper", "error": f"{type(exc).__name__}: {exc}"})
                        vae_encode_patched = None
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
                if call_kwargs.get("output_type") == "latent":
                    denoise_state["latents"] = frames_maybe
                else:
                    denoise_state["frames"] = (
                        frames_maybe[0]
                        if (isinstance(frames_maybe, list) and frames_maybe and isinstance(frames_maybe[0], list))
                        else frames_maybe
                    )
            else:
                denoise_state["latents"] = pipe_out
        finally:
            if vae_encode_patched is not None:
                try:
                    if "encode" in getattr(vae_encode_patched, "__dict__", {}):
                        del vae_encode_patched.__dict__["encode"]
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    logger.warning("Failed to restore temporary VAE encode wrapper: %s", msg)
                    offload_errors.append({"module": "vae", "op": "restore_encode", "error": msg})
            if pipe_cls_swapped:
                pipe.__class__ = orig_pipe_cls
            if proxy_installed:
                setattr(pipe, "transformer", orig_transformer)


def run_stage_2c_vae_decode(
    sub_guard: VRAMStageGuard,
    pipe: Any,
    *,
    family: str,
    torch_mod: Any,
    cuda_ok: bool,
    vram_budget_mib: int,
    eff_frames: int,
    eff_w: int,
    eff_h: int,
    configured_vae_dtype: str | None,
    denoise_state: dict[str, Any],
    decode_state: dict[str, Any],
    offload_errors: list[dict[str, str]],
) -> None:
    """Sub-stage 2c: Tiled VAE decode honoring configured fp16/bf16 dtype (ND-03)."""

    def _unload_vae() -> None:
        denoise_state["latents"] = None
        before = len(offload_errors)
        _offload_module(pipe, "vae", clear_attr=False, errors=offload_errors)
        if len(offload_errors) > before:
            new_errs = offload_errors[before:]
            joined = "; ".join(f"{e['module']}.{e['op']}: {e['error']}" for e in new_errs)
            raise RuntimeError(f"VAE offload failure: {joined}")

    with sub_guard.stage("stage_2c_vae_decode", f"{family}_vae", unload_fn=_unload_vae):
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

        # ND-03 fix: honor configured fp16/bf16 instead of hardcoded "float32".
        eff_vae_dtype = resolve_configured_dtype_name(configured_vae_dtype, fallback_obj=vae, default="bfloat16")
        bytes_per_elem = 4 if eff_vae_dtype == "float32" else 2
        decode_state["input_dtype"] = eff_vae_dtype
        sub_guard.record_planner_decision(
            stage="stage_2c_vae_decode",
            padded_shape=(1, eff_frames, eff_h, eff_w),
            input_dtype=eff_vae_dtype,
            planner_free_bytes=int(vram_budget_mib * 1024 * 1024),
            extra_reserved_bytes=0,
            working_bytes=int(eff_w * eff_h * bytes_per_elem * max(1, min(eff_frames, 8))),
            slice_bytes=int(320 * 256 * bytes_per_elem),
            groups_requested=1,
            groups_selected=1,
            head_frames=eff_frames,
            cache_offload=False,
            cache_compiled=False,
            actual_call_lengths=(eff_frames,),
        )
        if denoise_state["latents"] is not None and vae is not None and callable(getattr(vae, "decode", None)):
            eff_torch = torch_mod if torch_mod is not None else sys.modules.get("torch")
            infer_ctx_fn = getattr(eff_torch, "inference_mode", None) if eff_torch is not None else None
            infer_ctx = infer_ctx_fn() if callable(infer_ctx_fn) else nullcontext()
            latents_dec = denoise_state["latents"]
            raw_video: Any = None
            with infer_ctx:
                v_cfg = getattr(vae, "config", None)
                if (
                    torch_mod is not None
                    and v_cfg is not None
                    and getattr(v_cfg, "latents_mean", None) is not None
                    and getattr(v_cfg, "latents_std", None) is not None
                    and hasattr(latents_dec, "to")
                ):
                    vae_dtype = getattr(vae, "dtype", getattr(latents_dec, "dtype", None))
                    if vae_dtype is not None:
                        latents_dec = latents_dec.to(vae_dtype)
                    z_dim = int(getattr(v_cfg, "z_dim", _WAN22_TI2V_5B_LATENT_CHANNELS))
                    l_mean = torch_mod.tensor(v_cfg.latents_mean).view(1, z_dim, 1, 1, 1).to(latents_dec.device, latents_dec.dtype)
                    l_std = (1.0 / torch_mod.tensor(v_cfg.latents_std)).view(1, z_dim, 1, 1, 1).to(latents_dec.device, latents_dec.dtype)
                    latents_dec = latents_dec / l_std + l_mean
                if _supports_kwarg(vae.decode, "return_dict"):
                    dec_out = vae.decode(latents_dec, return_dict=False)
                    raw_video = dec_out[0] if isinstance(dec_out, tuple) else getattr(dec_out, "sample", dec_out)
                else:
                    dec_out = vae.decode(latents_dec)
                    raw_video = getattr(dec_out, "sample", dec_out)
                latents_dec = None
                vp = getattr(pipe, "video_processor", None)
                post_fn = getattr(vp, "postprocess_video", None) if vp is not None else None
                if callable(post_fn):
                    decode_state["frames"] = _unwrap_video_frames(post_fn(raw_video, output_type="np"))
                else:
                    decode_state["frames"] = _unwrap_video_frames(raw_video)
            raw_video = None
            decode_state["decode_mode"] = "tiled_vae_decode"
        elif denoise_state["frames"] is not None:
            decode_state["frames"] = denoise_state["frames"]
            decode_state["decode_mode"] = "pipeline_integrated"
        else:
            decode_state["frames"] = None
            decode_state["decode_mode"] = "no_frames_emitted"
