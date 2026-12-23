"""Pure-stdlib ComfyUI API workflow builder for ComfyUI-MiniMaxH3-PrefixStream.

Zero top-level heavy imports. Node class names and input schemas match live
`ComfyUI-MiniMaxH3-PrefixStream` (`nodes.py`) and `nodes_minimax_h3.py`:
- `MiniMaxContextAVVAEDecode` ALREADY crops `prefix_frames` / previous context,
  so `MiniMaxTrimPrefixLatent` is NOT chained after it (prevents 78f double-trim).
- `ref_audios` is capped at 3 matching `MiniMaxH3ReferenceToVideo` (`max=3`).
- Turbo LoRA is wired via `LoraLoaderModelOnly` (never passes CLIP) when `steps <= 10`.
- `MiniMaxSaveLatent` persists the full joint AV latent for the next segment.
- MiniMax-H3 weights are opt-in only under MiniMax-H3 Community License (excludes EU/UK/KR/US).
"""

from __future__ import annotations

from typing import Any

from koma_h3.runtime.h3 import (
    H3_FPS,
    MINIMAX_H3_LICENSE_INFO,
    _GraphBuilder,
    align_h3_canvas,
    align_h3_frames,
    resolve_h3_sigma_shifts,
    resolve_manifest_loaders,
    select_turbo_lora_for_steps,
)

PREFIX_STREAM_PREP_NODE = "MiniMaxPrefixCacheConfig"
PREFIX_STREAM_APPLIER_NODE = "MiniMaxPrefixCacheApplier"
PREFIX_STREAM_CLAMP_NODE = "MiniMaxPrefixCacheConfig"
PREFIX_STREAM_RGB_ANCHOR_NODE = "MiniMaxPrefixCacheConfig"
PREFIX_STREAM_ATTN_GUARD_NODE = "MiniMaxPrefixCacheConfig"
PREFIX_STREAM_LOAD_LATENT_NODE = "MiniMaxLoadLatent"
PREFIX_STREAM_SAVE_LATENT_NODE = "MiniMaxSaveLatent"
PREFIX_STREAM_DECODE_NODE = "MiniMaxContextAVVAEDecode"
# Retained as a constant only for legacy import compat; never chained after PREFIX_STREAM_DECODE_NODE.
PREFIX_STREAM_TRIM_NODE = "MiniMaxTrimPrefixLatent"
PREFIX_STREAM_COND_NODE = "MiniMaxH3ReferenceToVideo"
PREFIX_STREAM_SIGMA_SHIFT_NODE = "MiniMaxH3SigmaShift"

PREFIX_STREAM_MAX_REF_AUDIOS = 3
PREFIX_STREAM_DEFAULT_OVERLAP_FRAMES = 39  # 1.625s @ 24fps
PREFIX_STREAM_VALID_OVERLAP_FRAMES: tuple[int, ...] = (
    5, 22, 39, 56, 73, 90, 107, 124, 141, 158, 175, 192,
)
PREFIX_STREAM_VALID_ANCHOR_SINK_MODES: tuple[str, ...] = (
    "Off (Default)",
    "Deep Sink (60s+ 相对锚定)",
    "Origin 1f (Global RoPE)",
    "Fixed Shot Keystone (固定机位防劣化)",
)


def prefix_stream_runtime_metadata() -> dict[str, Any]:
    """Return declarative capabilities for MiniMaxH3-PrefixStream."""
    return {
        "family": "ComfyUI-MiniMaxH3-PrefixStream",
        "default_overlap_frames": PREFIX_STREAM_DEFAULT_OVERLAP_FRAMES,
        "default_overlap_seconds": round(PREFIX_STREAM_DEFAULT_OVERLAP_FRAMES / float(H3_FPS), 3),
        "default_anchor_sink_mode": "Off (Default)",
        "max_ref_audios": PREFIX_STREAM_MAX_REF_AUDIOS,
        "continuation_mode": "Native Masked AV (Recommended)",
        "spectral_clamp_supported": True,
        "lighting_block_attention_guard": True,
        "continuous_latent_decode": True,
        "chains_redundant_trim_after_context_decode": False,
        "saves_continuation_latent": True,
        "license": dict(MINIMAX_H3_LICENSE_INFO),
        "node_classes": {
            "config": PREFIX_STREAM_PREP_NODE,
            "applier": PREFIX_STREAM_APPLIER_NODE,
            "load_latent": PREFIX_STREAM_LOAD_LATENT_NODE,
            "save_latent": PREFIX_STREAM_SAVE_LATENT_NODE,
            "continuous_decode": PREFIX_STREAM_DECODE_NODE,
        },
    }


def build_prefix_stream_workflow(
    manifest: dict[str, Any] | None,
    prompt: str,
    *,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    overlap_frames: int = PREFIX_STREAM_DEFAULT_OVERLAP_FRAMES,
    steps: int = 8,
    cfg: float = 1.0,
    seed: int = 42,
    shift_video: float | None = None,
    shift_audio: float | None = None,
    shift_profile: str | None = None,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    use_turbo: bool = True,
    turbo_strength: float = 1.0,
    spectral_clamp: bool = True,
    spectral_clamp_sigma: float = 0.35,
    anchor_sink_mode: str = "Off (Default)",
    tail_noise_aug: float | None = None,
    ref_lighting_balance: float = 1.6,
    lighting_attn_guard: bool = True,
    dit_feature_guard: float = 0.55,
    prev_latent_file: str = "",
    prev_clip_index: int = 1,
    save_latent_prefix: str = "",
    save_clip_index: int | None = None,
    ref_images: list[str] | None = None,
    ref_audios: list[str] | None = None,
    portable_gguf: bool = False,
    filename_prefix: str = "open_koma/h3_prefix_stream",
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI-MiniMaxH3-PrefixStream API workflow without double-trimming."""
    if not isinstance(manifest, dict):
        raise ValueError("h3_prefix_stream backend requires a manifest dict")

    w, h = align_h3_canvas(width, height)
    frames = align_h3_frames(length)
    ov = int(overlap_frames)
    if ov < 1 or ov >= frames:
        raise ValueError(f"overlap_frames must satisfy 1 <= overlap_frames < {frames}, got {ov}")
    if ov not in PREFIX_STREAM_VALID_OVERLAP_FRAMES:
        raise ValueError(f"overlap_frames={ov} not in PrefixStream enum {PREFIX_STREAM_VALID_OVERLAP_FRAMES}")
    clamp_val = float(spectral_clamp_sigma)
    if not (0.0 < clamp_val <= 1.0):
        raise ValueError(f"spectral_clamp_sigma must lie in (0.0, 1.0], got {spectral_clamp_sigma}")
    sink_mode = str(anchor_sink_mode or "Off (Default)").strip()
    if sink_mode not in PREFIX_STREAM_VALID_ANCHOR_SINK_MODES:
        raise ValueError(f"anchor_sink_mode={sink_mode!r} not in {PREFIX_STREAM_VALID_ANCHOR_SINK_MODES}")

    # Only enable asymmetric tail noise aug by default when an anchor sink mode is active.
    if tail_noise_aug is None:
        eff_tail_noise = 0.0 if sink_mode == "Off (Default)" else 0.06
    else:
        eff_tail_noise = max(0.0, min(0.25, float(tail_noise_aug)))

    sv, sa = resolve_h3_sigma_shifts(manifest, shift_video=shift_video, shift_audio=shift_audio, profile=shift_profile)
    loaders = resolve_manifest_loaders(manifest, portable_gguf=portable_gguf)
    gb = _GraphBuilder()

    dit = loaders["dit"]
    dit_inputs: dict[str, Any] = {"unet_name": dit["filename"]}
    if dit["loader"] == "UNETLoader":
        dit_inputs["weight_dtype"] = dit["weight_dtype"]
    model_id = gb.add(dit["loader"], dit_inputs, title="Load MiniMax-H3 DiT")

    n_steps = max(1, int(steps))
    if use_turbo and n_steps <= 10:
        tl = select_turbo_lora_for_steps(loaders, n_steps, use_turbo=True)
        if tl is not None:
            model_id = gb.add(
                "LoraLoaderModelOnly",
                {
                    "model": [model_id, 0],
                    "lora_name": tl["filename"],
                    "strength_model": float(tl["default_strength"] if turbo_strength is None else turbo_strength),
                },
                title="Apply MiniMax-H3 Turbo LoRA (model-only)",
            )

    model_id = gb.add(
        PREFIX_STREAM_SIGMA_SHIFT_NODE,
        {"model": [model_id, 0], "shift_video": sv, "shift_audio": sa},
        title="MiniMaxH3SigmaShift (PrefixStream)",
    )

    te = loaders["text_encoder"]
    te_inputs: dict[str, Any] = {"clip_name": te["filename"], "type": te["clip_type"]}
    if te["loader"] == "CLIPLoader" and te.get("device") in ("default", "cpu"):
        te_inputs["device"] = te["device"]
    clip_id = gb.add(te["loader"], te_inputs, title="Load H3 Text Encoder")

    vvae = loaders["video_vae"]
    vvae_id = gb.add(vvae["loader"], {"vae_name": vvae["filename"]}, title="Load H3 Video VAE")
    avae = loaders["audio_vae"]
    avae_id = gb.add(avae["loader"], {"vae_name": avae["filename"]}, title="Load H3 Audio VAE")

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
    for j, aud in enumerate((ref_audios or [])[:PREFIX_STREAM_MAX_REF_AUDIOS]):
        aud_id = gb.add("LoadAudio", {"audio": str(aud)}, title=f"Ref Audio {j + 1}")
        cond_inputs[f"ref_audios.ref_audio_{j}"] = [aud_id, 0]
    cond_id = gb.add(PREFIX_STREAM_COND_NODE, cond_inputs, title="PrefixStream Conditioning")

    cfg_id = gb.add(
        PREFIX_STREAM_PREP_NODE,
        {
            "cache_mode": "Native Masked AV (Recommended)",
            "continuation_frames": str(ov),
            "audio_tail_carryover": "Match Video Handover",
            "audio_feather_ticks": 0,
            "video_context_denoise": 0.0,
            "audio_continuation_mode": "Auto (Recommended)",
            "anchor_sink_mode": sink_mode,
            "tail_noise_aug": eff_tail_noise,
            "spectral_clamp_strength": clamp_val if spectral_clamp else 0.0,
            "dit_feature_guard": float(dit_feature_guard) if lighting_attn_guard else 0.0,
            "ref_lighting_balance": float(ref_lighting_balance) if lighting_attn_guard else 1.0,
        },
        title="MiniMax H3 Continuation Config",
    )

    applier_inputs: dict[str, Any] = {
        "model": [model_id, 0],
        "conditioning": [cond_id, 0],
        "cache_config": [cfg_id, 0],
        "target_latent": [cond_id, 1],
    }
    prev_id: str | None = None
    if prev_latent_file:
        prev_id = gb.add(
            PREFIX_STREAM_LOAD_LATENT_NODE,
            {"latent_path": str(prev_latent_file), "clip_index": int(prev_clip_index)},
            title="Load Previous AV Latent",
        )
        applier_inputs["context_latent"] = [prev_id, 0]

    app_id = gb.add(PREFIX_STREAM_APPLIER_NODE, applier_inputs, title="MiniMax H3 Continuation Applier")

    noise_id = gb.add("RandomNoise", {"noise_seed": int(seed)}, title="RandomNoise")
    if float(cfg) <= 1.0 + 1e-6:
        guider_id = gb.add("BasicGuider", {"model": [app_id, 0], "conditioning": [app_id, 1]}, title="BasicGuider (CFG=1.0)")
    else:
        neg_id = gb.add("ConditioningZeroOut", {"conditioning": [app_id, 1]}, title="Negative ZeroOut")
        guider_id = gb.add(
            "CFGGuider",
            {"model": [app_id, 0], "positive": [app_id, 1], "negative": [neg_id, 0], "cfg": float(cfg)},
            title="CFGGuider",
        )
    sampler_id = gb.add("KSamplerSelect", {"sampler_name": str(sampler_name)}, title="KSamplerSelect")
    sigmas_id = gb.add(
        "BasicScheduler",
        {"model": [app_id, 0], "scheduler": str(scheduler), "steps": n_steps, "denoise": 1.0},
        title="BasicScheduler",
    )
    sample_id = gb.add(
        "SamplerCustomAdvanced",
        {"noise": [noise_id, 0], "guider": [guider_id, 0], "sampler": [sampler_id, 0], "sigmas": [sigmas_id, 0], "latent_image": [app_id, 3]},
        title="SamplerCustomAdvanced (PrefixStream)",
    )

    next_clip_idx = int(save_clip_index) if save_clip_index is not None else (int(prev_clip_index) + 1 if prev_id is not None else 1)
    gb.add(
        PREFIX_STREAM_SAVE_LATENT_NODE,
        {
            "latent": [sample_id, 0],
            "filename_prefix": str(save_latent_prefix or f"{filename_prefix}_latent"),
            "clip_index": max(0, next_clip_idx),
        },
        title="MiniMax H3 Save AV Latent",
    )

    # MiniMaxContextAVVAEDecode already crops prev_latent / minimax_prefix_frames;
    # chaining MiniMaxTrimPrefixLatent here would double-trim 2*overlap_frames (e.g. 78f).
    dec_inputs: dict[str, Any] = {
        "video_vae": [vvae_id, 0],
        "curr_latent": [sample_id, 0],
        "audio_vae": [avae_id, 0],
    }
    if prev_id is not None:
        dec_inputs["prev_latent"] = [prev_id, 0]
    dec_id = gb.add(PREFIX_STREAM_DECODE_NODE, dec_inputs, title="MiniMax H3 Context AV VAE Decode")

    create_id = gb.add(
        "CreateVideo",
        {"images": [dec_id, 0], "audio": [dec_id, 1], "fps": float(H3_FPS), "bit_depth": "auto", "color_space": "sRGB", "codec": "none"},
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
        title="SaveVideo (PrefixStream MP4)",
    )
    return gb.nodes


__all__ = [
    "PREFIX_STREAM_APPLIER_NODE",
    "PREFIX_STREAM_ATTN_GUARD_NODE",
    "PREFIX_STREAM_CLAMP_NODE",
    "PREFIX_STREAM_COND_NODE",
    "PREFIX_STREAM_DECODE_NODE",
    "PREFIX_STREAM_DEFAULT_OVERLAP_FRAMES",
    "PREFIX_STREAM_LOAD_LATENT_NODE",
    "PREFIX_STREAM_MAX_REF_AUDIOS",
    "PREFIX_STREAM_PREP_NODE",
    "PREFIX_STREAM_RGB_ANCHOR_NODE",
    "PREFIX_STREAM_SAVE_LATENT_NODE",
    "PREFIX_STREAM_SIGMA_SHIFT_NODE",
    "PREFIX_STREAM_TRIM_NODE",
    "PREFIX_STREAM_VALID_ANCHOR_SINK_MODES",
    "PREFIX_STREAM_VALID_OVERLAP_FRAMES",
    "build_prefix_stream_workflow",
    "prefix_stream_runtime_metadata",
]
