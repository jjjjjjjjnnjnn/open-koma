"""Pure-stdlib ComfyUI API workflow builder for pi-H3 1.5 (pi-Flow v2 + DWD).

Zero top-level torch import. Node class names and input schemas are aligned
verbatim with live ComfyUI v0.49.0 `/object_info` (`ComfyUI-piFlow` 1.4.4 +
built-in `comfy_extras/nodes_sparse_attention.py`).
"""

from __future__ import annotations

from typing import Any

from koma_h3.runtime.h3_graph import (
    H3_FPS,
    _GraphBuilder,
    align_h3_canvas,
    align_h3_frames,
    resolve_manifest_loaders,
)

# Live ComfyUI v0.49.0 / ComfyUI-piFlow 1.4.4 node class names.
PI_H3_MODEL_SAMPLING_NODE = "ModelSamplingPiFlow"
PI_H3_SCHEDULER_NODE = "pi-Flow Scheduler"
PI_H3_POLICY_NODE = "pi-Flow Sampler"
PI_H3_DWD_DECODE_NODE = "DWD Decode"
PI_H3_SPARK_ATTN_NODE = "BlockSparseAttention"
PI_H3_COND_NODE = "MiniMaxH3ReferenceToVideo"
PI_H3_I2V_COND_NODE = "MiniMaxH3ImageToVideo"
PI_H3_SIGMA_SHIFT_NODE = "MiniMaxH3SigmaShift"

PI_H3_MIN_COMFYUI_VERSION = "0.45.0"
PI_H3_SPARK_ATTN_MIN_VERSION = "0.48.0"
PI_H3_SUPPORTED_STEPS: tuple[int, ...] = (2, 4)


def _parse_semver(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in str(ver or "0.0.0").strip().lstrip("v").split("."):
        digits = ""
        for ch in tok:
            if ch.isdigit():
                digits += ch
            else:
                break
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def pi_h3_runtime_metadata() -> dict[str, Any]:
    """Return declarative compatibility metadata for pi-H3 1.5 (pi-Flow v2 + DWD)."""
    return {
        "family": "pi-H3 1.5",
        "sampler_policy": "pi-Flow v2",
        "min_comfyui_version": PI_H3_MIN_COMFYUI_VERSION,
        "spark_attn_min_version": PI_H3_SPARK_ATTN_MIN_VERSION,
        "supported_steps": list(PI_H3_SUPPORTED_STEPS),
        "default_max_raw_t": 1.0,
        "default_final_step_size_scale": 0.5,
        "direct_pixel_head": "DWD",
        "skips_3d_video_vae_decode": True,
        "fl2va_dwd_compatible": False,
        "fl2va_compatibility_note": (
            "DWD direct pixel decode targets Ref2VA/I2V conditioning; FL2VA requires full "
            "video VAE decode (set use_dwd_decode=False)."
        ),
        "node_classes": {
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
    use_spark_attn: bool = True,
    spark_keep_percent: float = 20.0,
    spark_min_tokens: int = 12288,
    use_dwd_head: bool = True,
    use_dwd_decode: bool = False,
    mode: str = "ref2va",
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    ref_images: list[str] | None = None,
    ref_audios: list[str] | None = None,
    comfyui_version: str = PI_H3_SPARK_ATTN_MIN_VERSION,
    filename_prefix: str = "open_koma/pi_h3_dwd",
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI v0.49.0 API workflow for pi-H3 1.5 (2/4-step pi-Flow v2 + DWD head)."""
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

    if _parse_semver(comfyui_version) < _parse_semver(PI_H3_MIN_COMFYUI_VERSION):
        raise ValueError(
            f"pi-H3 1.5 requires ComfyUI >= {PI_H3_MIN_COMFYUI_VERSION} (got {comfyui_version})"
        )
    if use_spark_attn and _parse_semver(comfyui_version) < _parse_semver(PI_H3_SPARK_ATTN_MIN_VERSION):
        raise ValueError(
            f"Spark-Attn requires ComfyUI >= {PI_H3_SPARK_ATTN_MIN_VERSION} (got {comfyui_version})"
        )

    mode_key = str(mode or "ref2va").strip().lower()
    is_fl2va = mode_key in ("fl2va", "first_last_frame")
    if is_fl2va and bool(use_dwd_decode):
        raise ValueError(
            "DWD direct pixel decode (use_dwd_decode=True) is incompatible with FL2VA mode; "
            "FL2VA requires full video VAE decode (set use_dwd_decode=False)."
        )
    effective_dwd = False if is_fl2va else bool(use_dwd_head or use_dwd_decode)

    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    loaders = resolve_manifest_loaders(manifest)

    gb = _GraphBuilder()
    dit = loaders["dit"]
    dit_inputs: dict[str, Any] = {"unet_name": dit["filename"]}
    if dit["loader"] == "UNETLoader":
        dit_inputs["weight_dtype"] = dit["weight_dtype"]
    model_id = gb.add(dit["loader"], dit_inputs, title="Load pi-H3 DiT")

    model_id = gb.add(
        PI_H3_SIGMA_SHIFT_NODE,
        {
            "model": [model_id, 0],
            "shift_video": float(shift_video),
            "shift_audio": float(shift_audio),
        },
        title="MiniMaxH3SigmaShift (pi-H3)",
    )

    model_id = gb.add(
        PI_H3_MODEL_SAMPLING_NODE,
        {
            "model": [model_id, 0],
            "shift": float(piflow_shift),
        },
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
            "clip": [clip_id, 0],
            "vae": [vvae_id, 0],
            "audio_vae": [avae_id, 0],
            "prompt": str(prompt),
            "width": w,
            "height": h,
            "length": frames,
            "ref_image_size": "match",
        }
        for i, img in enumerate((ref_images or [])[:9]):
            img_id = gb.add("LoadImage", {"image": str(img)}, title=f"Ref Image {i + 1}")
            cond_inputs[f"ref_images.ref_image_{i}"] = [img_id, 0]
        for j, aud in enumerate((ref_audios or [])[:4]):
            aud_id = gb.add("LoadAudio", {"audio": str(aud)}, title=f"Ref Audio {j + 1}")
            cond_inputs[f"ref_audios.ref_audio_{j}"] = [aud_id, 0]
        cond_id = gb.add(PI_H3_COND_NODE, cond_inputs, title="pi-H3 Ref2VA Conditioning")
    else:
        cond_id = gb.add(
            PI_H3_I2V_COND_NODE,
            {
                "clip": [clip_id, 0],
                "vae": [vvae_id, 0],
                "prompt": str(prompt),
                "width": w,
                "height": h,
                "length": frames,
            },
            title="pi-H3 Base Conditioning",
        )

    noise_id = gb.add("RandomNoise", {"noise_seed": int(seed)}, title="RandomNoise")
    guider_id = gb.add(
        "BasicGuider",
        {"model": [model_id, 0], "conditioning": [cond_id, 0]},
        title="BasicGuider (pi-H3)",
    )
    sampler_id = gb.add("KSamplerSelect", {"sampler_name": "euler"}, title="KSamplerSelect (euler)")
    sigmas_id = gb.add(
        PI_H3_SCHEDULER_NODE,
        {
            "model": [model_id, 0],
            "steps": n_steps,
            "min_raw_t": float(min_raw_t),
            "max_raw_t": float(max_raw_t),
            "final_step_size_scale": float(final_step_size_scale),
        },
        title=f"pi-Flow Scheduler ({n_steps} steps)",
    )
    sample_id = gb.add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [sampler_id, 0],
            "sigmas": [sigmas_id, 0],
            "latent_image": [cond_id, 1],
        },
        title="SamplerCustomAdvanced (pi-H3 1.5)",
    )

    if effective_dwd:
        # DWD Decode bypasses full 3D video VAE decode on the final step.
        video_out_id = gb.add(
            PI_H3_DWD_DECODE_NODE,
            {"samples": [sample_id, 0]},
            title="DWD Decode (Direct Pixel Head)",
        )
    else:
        fallback_title = (
            "FL2VA Compatibility Fallback Video VAE Decode"
            if is_fl2va
            else "Fallback Video VAE Decode"
        )
        video_out_id = gb.add(
            "VAEDecode",
            {"samples": [sample_id, 0], "vae": [vvae_id, 0]},
            title=fallback_title,
        )

    adec_id = gb.add(
        "VAEDecodeAudio",
        {"samples": [sample_id, 0], "vae": [avae_id, 0]},
        title="Decode MiniMax-H3 Audio",
    )
    create_id = gb.add(
        "CreateVideo",
        {
            "images": [video_out_id, 0],
            "audio": [adec_id, 0],
            "fps": float(H3_FPS),
            "bit_depth": "auto",
            "color_space": "sRGB",
            "codec": "none",
        },
        title="CreateVideo (24fps AV)",
    )
    gb.add(
        "SaveVideo",
        {
            "video": [create_id, 0],
            "filename_prefix": str(filename_prefix),
            "format": "mp4",
            "format.codec": "h264",
            "format.codec.encoding": "re-encode",
            "format.codec.encoding.crf": float(video_crf),
        },
        title="SaveVideo (pi-H3 MP4)",
    )
    return gb.nodes


__all__ = [
    "PI_H3_COND_NODE",
    "PI_H3_DWD_DECODE_NODE",
    "PI_H3_I2V_COND_NODE",
    "PI_H3_MIN_COMFYUI_VERSION",
    "PI_H3_MODEL_SAMPLING_NODE",
    "PI_H3_POLICY_NODE",
    "PI_H3_SCHEDULER_NODE",
    "PI_H3_SIGMA_SHIFT_NODE",
    "PI_H3_SPARK_ATTN_MIN_VERSION",
    "PI_H3_SPARK_ATTN_NODE",
    "PI_H3_SUPPORTED_STEPS",
    "build_pi_h3_workflow",
    "pi_h3_runtime_metadata",
]
