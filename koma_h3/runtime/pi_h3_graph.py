"""Pure-stdlib ComfyUI API workflow builder for pi-H3 1.5 (pi-Flow v2 + DWD).

Zero top-level heavy imports. Node class names and input schemas are aligned
verbatim with installed `ComfyUI-piFlow` v1.4.4 (`NODE_CLASS_MAPPINGS` and
`workflows/pi-H3-1_5-DWD.json`) and `nodes_minimax_h3.py`:
- Wires `"Load LakonLab Adapter"` (or `"Load pi-Flow Model"` / `"Load pi-Flow Model (GGUF)"`)
  upstream of `"DWD Decode"` so `patch_minimax_h3_dwd` attaches DWD pixels cleanly.
- Caps `ref_audios` at 3 matching `MiniMaxH3ReferenceToVideo` (`max=3`).
- Keeps `MiniMaxH3SigmaShift` and `ModelSamplingPiFlow` mutually exclusive so
  `ModelSamplingPiFlow(shift=3.2)` never clobbers `ModelSamplingAV`.
- Unifies decoding under `decode_mode="dwd"|"vae"` (deprecated bool aliases retained
  for backward compatibility without silent override conflicts).
- MiniMax-H3 weights are opt-in only under MiniMax-H3 Community License (excludes EU/UK/KR/US).
"""

from __future__ import annotations

from typing import Any

from koma_h3.runtime.h3 import (
    H3_FPS,
    MINIMAX_H3_LICENSE_INFO,
    _GraphBuilder,
    _extract_entry,
    _entry_filename,
    align_h3_canvas,
    align_h3_frames,
    resolve_h3_sigma_shifts,
    resolve_manifest_loaders,
)

# Exact ComfyUI NODE_CLASS_MAPPINGS keys from ComfyUI-piFlow v1.4.4 __init__.py.
PI_H3_ADAPTER_LOADER_NODE = "Load LakonLab Adapter"
PI_H3_PIFLOW_LOADER_NODE = "Load pi-Flow Model"
PI_H3_PIFLOW_LOADER_GGUF_NODE = "Load pi-Flow Model (GGUF)"
PI_H3_MODEL_SAMPLING_NODE = "ModelSamplingPiFlow"
PI_H3_SCHEDULER_NODE = "pi-Flow Scheduler"
PI_H3_POLICY_NODE = "pi-Flow Sampler"
PI_H3_DWD_DECODE_NODE = "DWD Decode"
PI_H3_SPARK_ATTN_NODE = "BlockSparseAttention"
PI_H3_COND_NODE = "MiniMaxH3ReferenceToVideo"
PI_H3_I2V_COND_NODE = "MiniMaxH3ImageToVideo"
PI_H3_SIGMA_SHIFT_NODE = "MiniMaxH3SigmaShift"

PI_H3_MAX_REF_AUDIOS = 3
PI_H3_MIN_COMFYUI_VERSION = "0.45.0"
PI_H3_SPARK_ATTN_MIN_VERSION = "0.48.0"
PI_H3_SUPPORTED_STEPS: tuple[int, ...] = (2, 4)

PI_H3_DEFAULT_DWD_ADAPTERS: dict[int, str] = {
    2: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
    4: "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
}
PI_H3_DEFAULT_VAE_ADAPTERS: dict[int, str] = {
    2: "pi_h3_1_5_2step_adapter.safetensors",
    4: "pi_h3_1_5_4step_adapter.safetensors",
}


def _parse_semver(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in str(ver or "0.0.0").strip().lstrip("v").split("."):
        digits = "".join(ch for ch in tok if ch.isdigit()) if tok and tok[0].isdigit() else ""
        if not digits and tok:
            for ch in tok:
                if ch.isdigit():
                    digits += ch
                else:
                    break
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def _resolve_decode_mode(
    *,
    is_fl2va: bool,
    decode_mode: str | None,
    use_dwd_head: bool | None,
    use_dwd_decode: bool | None,
) -> str:
    if decode_mode is not None:
        dm = str(decode_mode).strip().lower()
        if dm not in ("dwd", "vae"):
            raise ValueError(f"decode_mode must be 'dwd' or 'vae', got {decode_mode!r}")
        if is_fl2va and dm == "dwd":
            raise ValueError(
                "DWD direct pixel decode (decode_mode='dwd') is incompatible with FL2VA mode; "
                "FL2VA requires full video VAE decode (set decode_mode='vae')."
            )
        if use_dwd_decode is not None and bool(use_dwd_decode) != (dm == "dwd"):
            raise ValueError(f"Conflicting decode_mode={dm!r} and use_dwd_decode={use_dwd_decode!r}")
        return dm

    # Legacy boolean aliases: explicit use_dwd_decode takes precedence over use_dwd_head.
    if is_fl2va and bool(use_dwd_decode):
        raise ValueError(
            "DWD direct pixel decode (use_dwd_decode=True) is incompatible with FL2VA mode; "
            "FL2VA requires full video VAE decode (set decode_mode='vae')."
        )
    if use_dwd_decode is not None:
        return "dwd" if bool(use_dwd_decode) else "vae"
    if use_dwd_head is not None:
        return "vae" if is_fl2va else ("dwd" if bool(use_dwd_head) else "vae")
    return "vae" if is_fl2va else "dwd"


def _resolve_pih3_adapter_name(
    manifest: dict[str, Any],
    *,
    steps: int,
    decode_mode: str,
    adapter_name: str | None,
    require_explicit_adapter: bool,
) -> str:
    if adapter_name and str(adapter_name).strip():
        return str(adapter_name).strip()
    if decode_mode == "dwd":
        keys = (f"pi_h3_dwd_adapter_{steps}step", "pi_h3_dwd_adapter", "lakonlab_adapter", "pi_h3_adapter")
        default_name = PI_H3_DEFAULT_DWD_ADAPTERS[steps]
    else:
        keys = (f"pi_h3_adapter_{steps}step", "pi_h3_adapter", "lakonlab_adapter")
        default_name = PI_H3_DEFAULT_VAE_ADAPTERS[steps]
    entry = _extract_entry(manifest, *keys)
    found = _entry_filename(entry) if entry is not None else ""
    if found:
        return found
    if require_explicit_adapter:
        raise ValueError(f"Manifest missing pi-H3 adapter entry {keys!r} required for decode_mode={decode_mode!r}")
    return default_name


def pi_h3_runtime_metadata() -> dict[str, Any]:
    """Return declarative compatibility metadata for pi-H3 1.5 (pi-Flow v2 + DWD)."""
    return {
        "family": "pi-H3 1.5",
        "sampler_policy": "pi-Flow v2",
        "min_comfyui_version": PI_H3_MIN_COMFYUI_VERSION,
        "spark_attn_min_version": PI_H3_SPARK_ATTN_MIN_VERSION,
        "supported_steps": list(PI_H3_SUPPORTED_STEPS),
        "max_ref_audios": PI_H3_MAX_REF_AUDIOS,
        "default_max_raw_t": 1.0,
        "default_final_step_size_scale": 0.5,
        "direct_pixel_head": "DWD",
        "skips_3d_video_vae_decode": True,
        "fl2va_dwd_compatible": False,
        "fl2va_compatibility_note": (
            "DWD direct pixel decode targets Ref2VA/I2V conditioning; FL2VA requires full "
            "video VAE decode (set decode_mode='vae')."
        ),
        "model_sampling_policy": "minimax_h3_av (MiniMaxH3SigmaShift only; never clobbered by ModelSamplingPiFlow)",
        "license": dict(MINIMAX_H3_LICENSE_INFO),
        "node_classes": {
            "adapter_loader": PI_H3_ADAPTER_LOADER_NODE,
            "piflow_loader": PI_H3_PIFLOW_LOADER_NODE,
            "piflow_loader_gguf": PI_H3_PIFLOW_LOADER_GGUF_NODE,
            "model_sampling": PI_H3_MODEL_SAMPLING_NODE,
            "scheduler": PI_H3_SCHEDULER_NODE,
            "policy_sampler": PI_H3_POLICY_NODE,
            "dwd_decode": PI_H3_DWD_DECODE_NODE,
            "spark_attn": PI_H3_SPARK_ATTN_NODE,
        },
    }


def build_pi_h3_workflow(
    manifest: dict[str, Any] | None,
    prompt: str,
    *,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    steps: int = 4,
    seed: int = 42,
    min_raw_t: float = 0.0,
    max_raw_t: float = 1.0,
    final_step_size_scale: float = 0.5,
    piflow_shift: float = 3.2,
    model_sampling_mode: str = "minimax_h3_av",
    use_spark_attn: bool = True,
    spark_keep_percent: float = 20.0,
    spark_min_tokens: int = 12288,
    decode_mode: str | None = None,
    use_dwd_head: bool | None = None,
    use_dwd_decode: bool | None = None,
    adapter_name: str | None = None,
    adapter_strength: float = 1.0,
    use_piflow_loader: bool = False,
    require_explicit_adapter: bool = False,
    mode: str = "ref2va",
    shift_video: float | None = None,
    shift_audio: float | None = None,
    shift_profile: str | None = None,
    ref_images: list[str] | None = None,
    ref_audios: list[str] | None = None,
    portable_gguf: bool = False,
    comfyui_version: str = PI_H3_SPARK_ATTN_MIN_VERSION,
    filename_prefix: str = "open_koma/pi_h3_dwd",
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI-piFlow v1.4.4 workflow for pi-H3 1.5 (2/4-step pi-Flow v2)."""
    if not isinstance(manifest, dict):
        raise ValueError("pi_h3_dwd backend requires a manifest dict")
    n_steps = int(steps)
    if n_steps not in PI_H3_SUPPORTED_STEPS:
        raise ValueError(f"pi-H3 1.5 supports steps in {PI_H3_SUPPORTED_STEPS}, got {steps}")
    if float(min_raw_t) < 0.0 or float(min_raw_t) >= float(max_raw_t):
        raise ValueError(f"Expected 0 <= min_raw_t < max_raw_t, got ({min_raw_t}, {max_raw_t})")
    if float(max_raw_t) <= 0.0 or float(max_raw_t) > 1.0:
        raise ValueError(f"max_raw_t must lie in (0, 1.0], got {max_raw_t}")
    if float(final_step_size_scale) <= 0.0 or float(final_step_size_scale) > 1.0:
        raise ValueError(f"final_step_size_scale must lie in (0, 1.0], got {final_step_size_scale}")
    if not (0.5 <= float(spark_keep_percent) <= 95.0):
        raise ValueError(f"spark_keep_percent must lie in [0.5, 95.0], got {spark_keep_percent}")
    sampling_key = str(model_sampling_mode or "minimax_h3_av").strip().lower()
    if sampling_key not in ("minimax_h3_av", "piflow"):
        raise ValueError(f"model_sampling_mode must be 'minimax_h3_av' or 'piflow', got {model_sampling_mode!r}")

    if _parse_semver(comfyui_version) < _parse_semver(PI_H3_MIN_COMFYUI_VERSION):
        raise ValueError(f"pi-H3 1.5 requires ComfyUI >= {PI_H3_MIN_COMFYUI_VERSION} (got {comfyui_version})")
    if use_spark_attn and _parse_semver(comfyui_version) < _parse_semver(PI_H3_SPARK_ATTN_MIN_VERSION):
        raise ValueError(f"Spark-Attn requires ComfyUI >= {PI_H3_SPARK_ATTN_MIN_VERSION} (got {comfyui_version})")

    mode_key = str(mode or "ref2va").strip().lower()
    is_fl2va = mode_key in ("fl2va", "first_last_frame")
    eff_decode_mode = _resolve_decode_mode(
        is_fl2va=is_fl2va, decode_mode=decode_mode, use_dwd_head=use_dwd_head, use_dwd_decode=use_dwd_decode,
    )
    resolved_adapter = _resolve_pih3_adapter_name(
        manifest, steps=n_steps, decode_mode=eff_decode_mode,
        adapter_name=adapter_name, require_explicit_adapter=require_explicit_adapter,
    )

    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    sv, sa = resolve_h3_sigma_shifts(manifest, shift_video=shift_video, shift_audio=shift_audio, profile=shift_profile)
    loaders = resolve_manifest_loaders(manifest, portable_gguf=portable_gguf)

    gb = _GraphBuilder()
    dit = loaders["dit"]
    is_gguf = dit["filename"].lower().endswith(".gguf")
    if use_piflow_loader:
        if is_gguf:
            model_id = gb.add(
                PI_H3_PIFLOW_LOADER_GGUF_NODE,
                {
                    "model_name": dit["filename"],
                    "dequant_dtype": "default",
                    "patch_dtype": "default",
                    "patch_on_device": False,
                    "adapter_name": resolved_adapter,
                    "adapter_strength": float(adapter_strength),
                },
                title="Load pi-Flow Model (GGUF)",
            )
        else:
            model_id = gb.add(
                PI_H3_PIFLOW_LOADER_NODE,
                {
                    "model_name": dit["filename"],
                    "weight_dtype": dit["weight_dtype"],
                    "adapter_name": resolved_adapter,
                    "adapter_strength": float(adapter_strength),
                },
                title="Load pi-Flow Model",
            )
    else:
        dit_inputs: dict[str, Any] = {"unet_name": dit["filename"]}
        if dit["loader"] == "UNETLoader":
            dit_inputs["weight_dtype"] = dit["weight_dtype"]
        model_id = gb.add(dit["loader"], dit_inputs, title="Load pi-H3 DiT")
        model_id = gb.add(
            PI_H3_ADAPTER_LOADER_NODE,
            {
                "model": [model_id, 0],
                "adapter_name": resolved_adapter,
                "adapter_strength": float(adapter_strength),
            },
            title=f"Load LakonLab Adapter ({n_steps}-step {eff_decode_mode})",
        )

    # Keep MiniMaxH3SigmaShift (AV video+audio schedule) and ModelSamplingPiFlow mutually exclusive.
    if sampling_key == "minimax_h3_av":
        model_id = gb.add(
            PI_H3_SIGMA_SHIFT_NODE,
            {"model": [model_id, 0], "shift_video": sv, "shift_audio": sa},
            title="MiniMaxH3SigmaShift (pi-H3 AV)",
        )
    else:
        model_id = gb.add(
            PI_H3_MODEL_SAMPLING_NODE,
            {"model": [model_id, 0], "shift": float(piflow_shift)},
            title="ModelSamplingPiFlow",
        )

    if use_spark_attn:
        model_id = gb.add(
            PI_H3_SPARK_ATTN_NODE,
            {
                "model": [model_id, 0],
                "selection": "spark-attn",
                "selection.keep_percent": float(spark_keep_percent),
                "start_percent": 0.0,
                "end_percent": 1.0,
                "dense_blocks": "",
                "min_tokens": int(spark_min_tokens),
                "extra_tokens": 0,
                "sink_conditioning": "exact_kv_and_rows",
                "verbose": False,
            },
            title="BlockSparseAttention (spark-attn)",
        )

    te = loaders["text_encoder"]
    te_inputs: dict[str, Any] = {"clip_name": te["filename"], "type": te["clip_type"]}
    if te["loader"] == "CLIPLoader" and te.get("device") in ("default", "cpu"):
        te_inputs["device"] = te["device"]
    clip_id = gb.add(te["loader"], te_inputs, title="Load H3 Text Encoder")
    vvae = loaders["video_vae"]
    vvae_id = gb.add(vvae["loader"], {"vae_name": vvae["filename"]}, title="Load H3 Video VAE (cond)")
    avae = loaders["audio_vae"]
    avae_id = gb.add(avae["loader"], {"vae_name": avae["filename"]}, title="Load H3 Audio VAE")

    if ref_images or ref_audios:
        cond_inputs: dict[str, Any] = {
            "clip": [clip_id, 0], "vae": [vvae_id, 0], "audio_vae": [avae_id, 0],
            "prompt": str(prompt), "width": w, "height": h, "length": frames, "ref_image_size": "match",
        }
        for i, img in enumerate((ref_images or [])[:9]):
            cond_inputs[f"ref_images.ref_image_{i}"] = [gb.add("LoadImage", {"image": str(img)}, title=f"Ref Image {i + 1}"), 0]
        for j, aud in enumerate((ref_audios or [])[:PI_H3_MAX_REF_AUDIOS]):
            cond_inputs[f"ref_audios.ref_audio_{j}"] = [gb.add("LoadAudio", {"audio": str(aud)}, title=f"Ref Audio {j + 1}"), 0]
        cond_id = gb.add(PI_H3_COND_NODE, cond_inputs, title="pi-H3 Ref2VA Conditioning")
    else:
        cond_id = gb.add(
            PI_H3_I2V_COND_NODE,
            {"clip": [clip_id, 0], "vae": [vvae_id, 0], "prompt": str(prompt), "width": w, "height": h, "length": frames},
            title="pi-H3 Base Conditioning",
        )

    noise_id = gb.add("RandomNoise", {"noise_seed": int(seed)}, title="RandomNoise")
    guider_id = gb.add("BasicGuider", {"model": [model_id, 0], "conditioning": [cond_id, 0]}, title="BasicGuider (pi-H3)")
    sampler_id = gb.add("KSamplerSelect", {"sampler_name": "euler"}, title="KSamplerSelect (euler)")
    sigmas_id = gb.add(
        PI_H3_SCHEDULER_NODE,
        {
            "model": [model_id, 0], "steps": n_steps,
            "min_raw_t": float(min_raw_t), "max_raw_t": float(max_raw_t),
            "final_step_size_scale": float(final_step_size_scale),
        },
        title=f"pi-Flow Scheduler ({n_steps} steps)",
    )
    sample_id = gb.add(
        "SamplerCustomAdvanced",
        {"noise": [noise_id, 0], "guider": [guider_id, 0], "sampler": [sampler_id, 0], "sigmas": [sigmas_id, 0], "latent_image": [cond_id, 1]},
        title="SamplerCustomAdvanced (pi-H3 1.5)",
    )

    if eff_decode_mode == "dwd":
        video_out_id = gb.add(PI_H3_DWD_DECODE_NODE, {"samples": [sample_id, 0]}, title="DWD Decode (Direct Pixel Head)")
    else:
        video_out_id = gb.add(
            "VAEDecode",
            {"samples": [sample_id, 0], "vae": [vvae_id, 0]},
            title="FL2VA Compatibility Fallback Video VAE Decode" if is_fl2va else "Video VAE Decode",
        )

    adec_id = gb.add("VAEDecodeAudio", {"samples": [sample_id, 0], "vae": [avae_id, 0]}, title="Decode MiniMax-H3 Audio")
    create_id = gb.add(
        "CreateVideo",
        {"images": [video_out_id, 0], "audio": [adec_id, 0], "fps": float(H3_FPS), "bit_depth": "auto", "color_space": "sRGB", "codec": "none"},
        title="CreateVideo (24fps AV)",
    )
    gb.add(
        "SaveVideo",
        {
            "video": [create_id, 0], "filename_prefix": str(filename_prefix),
            "format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": float(video_crf),
        },
        title="SaveVideo (pi-H3 MP4)",
    )
    return gb.nodes


__all__ = [
    "PI_H3_ADAPTER_LOADER_NODE",
    "PI_H3_COND_NODE",
    "PI_H3_DEFAULT_DWD_ADAPTERS",
    "PI_H3_DEFAULT_VAE_ADAPTERS",
    "PI_H3_DWD_DECODE_NODE",
    "PI_H3_I2V_COND_NODE",
    "PI_H3_MAX_REF_AUDIOS",
    "PI_H3_MIN_COMFYUI_VERSION",
    "PI_H3_MODEL_SAMPLING_NODE",
    "PI_H3_PIFLOW_LOADER_GGUF_NODE",
    "PI_H3_PIFLOW_LOADER_NODE",
    "PI_H3_POLICY_NODE",
    "PI_H3_SCHEDULER_NODE",
    "PI_H3_SIGMA_SHIFT_NODE",
    "PI_H3_SPARK_ATTN_MIN_VERSION",
    "PI_H3_SPARK_ATTN_NODE",
    "PI_H3_SUPPORTED_STEPS",
    "build_pi_h3_workflow",
    "pi_h3_runtime_metadata",
]
