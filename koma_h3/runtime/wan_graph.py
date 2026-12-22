"""Pure-stdlib ComfyUI API graph compiler for Wan 2.1/2.2 video generation.

Zero top-level torch import. Aligned verbatim with ComfyUI v0.37.0 schemas:
- comfy_extras/nodes_wan.py (WanImageToVideo: positive, negative, latent outputs)
- nodes.py (UNETLoader, CLIPLoader type='wan', CLIPTextEncode, VAELoader, KSampler, VAEDecodeTiled)
- comfy_extras/nodes_model_advanced.py (ModelSamplingSD3 shift=8.0)
- custom_nodes/ComfyUI-GGUF (UnetLoaderGGUF for 8 GB tier)
- comfy_extras/nodes_seedvr.py (optional SeedVR2 4K handoff)
- comfy_extras/nodes_video.py (CreateVideo, SaveVideo DynamicCombo dotted keys)
"""

from __future__ import annotations

import math
from typing import Any

from koma_h3.runtime.h3_graph import _GraphBuilder, _entry_filename, _entry_loader, _extract_entry

WAN_FPS = 16
WAN_5B_FPS = 24
WAN_CANVAS_MULTIPLE = 16
WAN_5B_CANVAS_MULTIPLE = 32
WAN_MAX_PIXELS = 1280 * 720
WAN_DEFAULT_SHIFT = 8.0
WAN_VRAM_FP8_TIER_GB = 16.0

DEFAULT_WAN_GGUF_DIT = "wan2.2_ti2v_5b_Q4_K_M.gguf"
DEFAULT_WAN_FP8_DIT = "wan2.2_i2v_14b_fp8_e4m3fn.safetensors"
DEFAULT_WAN_TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
DEFAULT_WAN_VIDEO_VAE = "wan_2.1_vae.safetensors"  # 16 latent channels, spatial reduction 8 (A14B / Wan 2.1)
DEFAULT_WAN22_5B_VAE = "wan2.2_vae.safetensors"  # 48 latent channels, spatial reduction 16 (TI2V-5B)
DEFAULT_REAL_CUGAN_MODEL = "2xHFA2kReal-CUGAN.safetensors"
DEFAULT_SEEDVR2_DIT = "seedvr2_3b_int8_convrot.safetensors"
DEFAULT_SEEDVR2_VAE = "seedvr2_ema_vae_fp16.safetensors"

SUPPORTED_WAN_UPSCALERS = ("none", "real_cugan", "seedvr2")
SUPPORTED_WAN_PRESETS = ("auto", "ti2v_5b", "i2v_a14b", "legacy_wan21")

_VAE_48CH_MARKERS = ("wan2.2_vae", "wan2_2_vae", "wan22_vae")
_VAE_16CH_MARKERS = ("wan_2.1_vae", "wan2.1_vae", "wan_2_1_vae", "wan21_vae")


def _vae_channels_from_name(vae_name: str) -> int | None:
    """Classify a Wan VAE filename as 48-channel (Wan 2.2 5B), 16-channel (Wan 2.1), or unknown."""
    low = str(vae_name or "").lower()
    if any(m in low for m in _VAE_48CH_MARKERS):
        return 48
    if any(m in low for m in _VAE_16CH_MARKERS):
        return 16
    return None


def _normalize_wan_preset(preset: str | None) -> str:
    key = str(preset or "auto").strip().lower()
    if key not in SUPPORTED_WAN_PRESETS:
        raise ValueError(f"Unsupported Wan preset {preset!r}; expected one of {SUPPORTED_WAN_PRESETS}")
    return key


def align_wan_frames(n: int) -> int:
    """Snap frame count UP to Wan's 4n+1 temporal grid (minimum 1)."""
    count = max(1, int(n))
    rem = (count - 1) % 4
    return count if rem == 0 else count + (4 - rem)


def wan_latent_t(frame_count: int) -> int:
    """Return Wan VAE temporal latent length matching ((length - 1) // 4) + 1."""
    fc = align_wan_frames(frame_count)
    return ((fc - 1) // 4) + 1


def align_wan_canvas(
    width: int,
    height: int,
    *,
    max_pixels: int = WAN_MAX_PIXELS,
    multiple: int = WAN_CANVAS_MULTIPLE,
) -> tuple[int, int]:
    """Round canvas dimensions to multiples of `multiple` (16, or 32 for Wan 2.2 5B) and clamp area."""
    m = max(1, int(multiple))
    w = max(m, int(width))
    h = max(m, int(height))
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / float(w * h))
        w = max(m, int(round((w * scale) / m)) * m)
        h = max(m, int(round((h * scale) / m)) * m)
    else:
        w = max(m, int(round(w / m)) * m)
        h = max(m, int(round(h / m)) * m)
    while w * h > max_pixels and max(w, h) > m:
        if w >= h:
            w -= m
        else:
            h -= m
    return w, h


def _clamp_vae_tiled_params(
    tile_size: int,
    overlap: int,
    temporal_size: int,
    temporal_overlap: int,
) -> dict[str, int]:
    """Enforce ComfyUI v0.37.0 VAEDecodeTiled schema constraints."""
    ts = max(64, (int(tile_size) // 32) * 32)
    ov = max(0, (int(overlap) // 32) * 32)
    if ts < ov * 4:
        ov = max(0, ((ts // 4) // 32) * 32)
    t_ov = max(4, (int(temporal_overlap) // 4) * 4)
    t_sz = max(8, (int(temporal_size) // 4) * 4)
    if t_sz < t_ov * 2:
        t_sz = t_ov * 2
    return {
        "tile_size": ts,
        "overlap": ov,
        "temporal_size": t_sz,
        "temporal_overlap": t_ov,
    }


def resolve_wan_loaders(
    manifest: dict[str, Any] | None = None,
    *,
    vram_tier_gb: float = 8.0,
    preset: str = "auto",
) -> dict[str, Any]:
    """Resolve Wan 2.1/2.2 loader classes and filenames for 8 GB GGUF or 24 GB FP8 tiers.

    `preset` splits the two incompatible Wan 2.2 latent spaces:
    - `ti2v_5b`: 48-channel `wan2.2_vae.safetensors` (spatial reduction 16) + `Wan22ImageToVideoLatent`.
    - `i2v_a14b` / `legacy_wan21`: 16-channel `wan_2.1_vae.safetensors` (spatial reduction 8) + `WanImageToVideo`.
    - `auto`: infer from the DiT filename (`5b` / `14b`) unless the manifest pins a VAE.
    """
    preset_key = _normalize_wan_preset(preset)
    src = manifest if isinstance(manifest, dict) else {}
    use_fp8_tier = float(vram_tier_gb) >= WAN_VRAM_FP8_TIER_GB

    dit_entry = _extract_entry(src, "wan_dit", "dit", "diffusion_model", "unet", "transformer")
    if dit_entry is not None and _entry_filename(dit_entry):
        dit_name = _entry_filename(dit_entry)
        is_gguf = dit_name.lower().endswith(".gguf")
        default_loader = "UnetLoaderGGUF" if is_gguf else "UNETLoader"
        dit_loader = _entry_loader(dit_entry, default_loader)
        if not is_gguf and dit_loader == "UnetLoaderGGUF":
            dit_loader = "UNETLoader"
        default_dtype = "default" if is_gguf else ("fp8_e4m3fn" if use_fp8_tier else "default")
        dit_dtype = str(dit_entry.get("weight_dtype") or default_dtype)
    elif use_fp8_tier:
        dit_name = DEFAULT_WAN_FP8_DIT
        dit_loader = "UNETLoader"
        dit_dtype = "fp8_e4m3fn"
    else:
        dit_name = DEFAULT_WAN_GGUF_DIT
        dit_loader = "UnetLoaderGGUF"
        dit_dtype = "default"

    clip_entry = _extract_entry(src, "wan_text_encoder", "umt5_xxl", "text_encoder", "clip")
    if clip_entry is not None and _entry_filename(clip_entry):
        clip_name = _entry_filename(clip_entry)
        clip_loader = _entry_loader(
            clip_entry,
            "CLIPLoaderGGUF" if clip_name.lower().endswith(".gguf") else "CLIPLoader",
        )
        clip_device = str(clip_entry.get("device") or "default")
    else:
        clip_name = DEFAULT_WAN_TEXT_ENCODER
        clip_loader = "CLIPLoader"
        clip_device = "default"

    dit_low = dit_name.lower()
    dit_is_5b = "5b" in dit_low
    dit_is_14b = "14b" in dit_low

    vae_entry = _extract_entry(src, "wan_video_vae", "wan_vae", "video_vae", "vae")
    vae_explicit = vae_entry is not None and bool(_entry_filename(vae_entry))
    explicit_vae_name = _entry_filename(vae_entry) if vae_explicit else ""
    explicit_vae_ch = _vae_channels_from_name(explicit_vae_name) if vae_explicit else None

    if preset_key == "auto":
        if explicit_vae_ch == 48:
            resolved_preset = "ti2v_5b"
        elif explicit_vae_ch == 16:
            resolved_preset = "i2v_a14b" if dit_is_14b else "legacy_wan21"
        elif dit_is_5b and not dit_is_14b:
            resolved_preset = "ti2v_5b"
        elif dit_is_14b:
            resolved_preset = "i2v_a14b"
        else:
            resolved_preset = "legacy_wan21"
    else:
        resolved_preset = preset_key

    expected_channels = 48 if resolved_preset == "ti2v_5b" else 16

    if explicit_vae_ch is not None and explicit_vae_ch != expected_channels:
        raise ValueError(
            f"Wan preset {resolved_preset!r} expects a {expected_channels}-channel VAE but manifest pins "
            f"{explicit_vae_name!r} ({explicit_vae_ch}-channel). Wan 2.2 TI2V-5B uses the 48-channel "
            f"{DEFAULT_WAN22_5B_VAE!r}; Wan 2.1 / A14B use the 16-channel {DEFAULT_WAN_VIDEO_VAE!r}."
        )
    if resolved_preset == "ti2v_5b" and dit_is_14b:
        raise ValueError(
            f"Wan preset 'ti2v_5b' (48-channel latents) is incompatible with 14B DiT {dit_name!r} (16-channel)."
        )
    if resolved_preset == "i2v_a14b" and dit_is_5b and not dit_is_14b:
        raise ValueError(
            f"Wan preset 'i2v_a14b' (16-channel latents) is incompatible with 5B DiT {dit_name!r} (48-channel)."
        )

    if vae_explicit:
        vae_name = explicit_vae_name
        vae_loader = _entry_loader(
            vae_entry,
            "VAELoaderGGUF" if vae_name.lower().endswith(".gguf") else "VAELoader",
        )
    else:
        vae_name = DEFAULT_WAN22_5B_VAE if expected_channels == 48 else DEFAULT_WAN_VIDEO_VAE
        vae_loader = "VAELoader"

    cugan_entry = _extract_entry(src, "real_cugan_2x", "real_cugan")
    if cugan_entry is not None and _entry_filename(cugan_entry):
        cugan_info = {
            "filename": _entry_filename(cugan_entry),
            "loader": _entry_loader(cugan_entry, "UpscaleModelLoader"),
        }
    else:
        cugan_info = {
            "filename": DEFAULT_REAL_CUGAN_MODEL,
            "loader": "UpscaleModelLoader",
        }

    s_dit_entry = _extract_entry(src, "seedvr2_dit")
    if s_dit_entry is not None and _entry_filename(s_dit_entry):
        s_fn = _entry_filename(s_dit_entry)
        s_dit_info = {
            "filename": s_fn,
            "loader": _entry_loader(s_dit_entry, "UnetLoaderGGUF" if s_fn.lower().endswith(".gguf") else "UNETLoader"),
            "weight_dtype": str(s_dit_entry.get("weight_dtype") or "default"),
        }
    else:
        s_dit_info = {
            "filename": DEFAULT_SEEDVR2_DIT,
            "loader": "UNETLoader",
            "weight_dtype": "default",
        }

    s_vae_entry = _extract_entry(src, "seedvr2_vae")
    if s_vae_entry is not None and _entry_filename(s_vae_entry):
        s_vae_info = {
            "filename": _entry_filename(s_vae_entry),
            "loader": _entry_loader(s_vae_entry, "VAELoader"),
        }
    else:
        s_vae_info = {
            "filename": DEFAULT_SEEDVR2_VAE,
            "loader": "VAELoader",
        }

    return {
        "dit": {
            "filename": dit_name,
            "loader": dit_loader,
            "weight_dtype": dit_dtype,
        },
        "text_encoder": {
            "filename": clip_name,
            "loader": clip_loader,
            "clip_type": "wan",
            "device": clip_device,
        },
        "video_vae": {
            "filename": vae_name,
            "loader": vae_loader,
        },
        "real_cugan_2x": cugan_info,
        "seedvr2_dit": s_dit_info,
        "seedvr2_vae": s_vae_info,
        "vram_tier_gb": float(vram_tier_gb),
        "resolved_preset": resolved_preset,
        "expected_latent_channels": expected_channels,
        "vae_spatial_reduction": 16 if expected_channels == 48 else 8,
        "latent_node": "Wan22ImageToVideoLatent" if expected_channels == 48 else "WanImageToVideo",
        "default_fps": WAN_5B_FPS if expected_channels == 48 else WAN_FPS,
    }


def _attach_wan_upscaler(
    gb: _GraphBuilder,
    images_ref: list[Any],
    loaders: dict[str, Any],
    *,
    upscaler: str,
    target_width: int,
    target_height: int,
    real_cugan_passes: int,
    seedvr2_frames_per_chunk: int,
    seedvr2_temporal_overlap: int,
    seedvr2_steps: int,
    seedvr2_color_correction: str,
    seed: int,
) -> list[Any]:
    choice = str(upscaler or "none").strip().lower()
    if choice in ("", "none"):
        return images_ref
    if choice not in SUPPORTED_WAN_UPSCALERS:
        raise ValueError(f"Unsupported Wan upscaler {upscaler!r}; expected one of {SUPPORTED_WAN_UPSCALERS}")

    if choice == "real_cugan":
        cugan = loaders["real_cugan_2x"]
        model_id = gb.add(
            cugan["loader"],
            {"model_name": cugan["filename"]},
            title="Load Real-CUGAN 2x",
        )
        cur_ref = images_ref
        for idx in range(max(1, int(real_cugan_passes))):
            up_id = gb.add(
                "ImageUpscaleWithModel",
                {"upscale_model": [model_id, 0], "image": cur_ref},
                title=f"Real-CUGAN Upscale Pass {idx + 1}",
            )
            cur_ref = [up_id, 0]
        scaled_id = gb.add(
            "ImageScale",
            {
                "image": cur_ref,
                "upscale_method": "lanczos",
                "width": int(target_width),
                "height": int(target_height),
                "crop": "center",
            },
            title="Scale to 4K Target",
        )
        return [scaled_id, 0]

    # SeedVR2 4K handoff aligned with comfy_extras/nodes_seedvr.py
    if seedvr2_color_correction not in ("lab", "wavelet", "adain", "none"):
        raise ValueError(f"Unsupported seedvr2_color_correction: {seedvr2_color_correction!r}")
    fpc = align_wan_frames(seedvr2_frames_per_chunk)
    s_dit = loaders["seedvr2_dit"]
    s_vae = loaders["seedvr2_vae"]

    s_dit_inputs: dict[str, Any] = {"unet_name": s_dit["filename"]}
    if s_dit["loader"] == "UNETLoader":
        s_dit_inputs["weight_dtype"] = s_dit.get("weight_dtype", "default")
    s_dit_id = gb.add(s_dit["loader"], s_dit_inputs, title="Load SeedVR2 DiT")
    s_vae_id = gb.add(s_vae["loader"], {"vae_name": s_vae["filename"]}, title="Load SeedVR2 VAE")

    scale_id = gb.add(
        "ImageScale",
        {
            "image": images_ref,
            "upscale_method": "lanczos",
            "width": int(target_width),
            "height": int(target_height),
            "crop": "center",
        },
        title="SeedVR2 Resize to Target",
    )
    prep_id = gb.add("SeedVR2Preprocess", {"resized_images": [scale_id, 0]}, title="SeedVR2Preprocess")
    enc_id = gb.add("VAEEncode", {"pixels": [prep_id, 0], "vae": [s_vae_id, 0]}, title="SeedVR2 VAEEncode")
    chunk_id = gb.add(
        "SeedVR2TemporalChunk",
        {
            "latent": [enc_id, 0],
            "temporal_overlap": max(0, int(seedvr2_temporal_overlap)),
            "chunking_mode": "manual",
            "chunking_mode.frames_per_chunk": fpc,
        },
        title="SeedVR2TemporalChunk",
    )
    cond_id = gb.add(
        "SeedVR2Conditioning",
        {"model": [s_dit_id, 0], "vae_conditioning": [chunk_id, 0]},
        title="SeedVR2Conditioning",
    )
    ks_id = gb.add(
        "KSampler",
        {
            "model": [s_dit_id, 0],
            "seed": int(seed),
            "steps": max(1, int(seedvr2_steps)),
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": [cond_id, 0],
            "negative": [cond_id, 1],
            "latent_image": [chunk_id, 0],
            "denoise": 1.0,
        },
        title="SeedVR2 KSampler",
    )
    merge_id = gb.add(
        "SeedVR2TemporalMerge",
        {"latents": [ks_id, 0], "temporal_overlap": [chunk_id, 1]},
        title="SeedVR2TemporalMerge",
    )
    dec_id = gb.add(
        "VAEDecodeTiled",
        {
            "samples": [merge_id, 0],
            "vae": [s_vae_id, 0],
            "tile_size": 512,
            "overlap": 64,
            "temporal_size": 8,
            "temporal_overlap": 4,
        },
        title="SeedVR2 VAEDecodeTiled",
    )
    post_id = gb.add(
        "SeedVR2PostProcessing",
        {
            "images": [dec_id, 0],
            "original_resized_images": [scale_id, 0],
            "color_correction_method": seedvr2_color_correction,
        },
        title="SeedVR2PostProcessing",
    )
    return [post_id, 0]


def build_wan_i2v_workflow(
    prompt: str,
    *,
    manifest: dict[str, Any] | None = None,
    negative_prompt: str = "blurry, flickering, static frame, watermark, text overlay, distorted anatomy",
    start_image: str | None = None,
    voice_adr_audio: str | None = None,
    width: int = 832,
    height: int = 480,
    length: int = 81,
    fps: float | None = None,
    steps: int = 20,
    cfg: float = 5.0,
    seed: int = 42,
    shift: float = WAN_DEFAULT_SHIFT,
    sampler_name: str = "uni_pc",
    scheduler: str = "simple",
    vram_tier_gb: float = 8.0,
    tile_size: int = 512,
    tile_overlap: int = 64,
    temporal_size: int = 64,
    temporal_overlap: int = 8,
    upscaler: str | None = None,
    target_width: int = 3840,
    target_height: int = 2160,
    real_cugan_passes: int = 2,
    seedvr2_frames_per_chunk: int = 5,
    seedvr2_temporal_overlap: int = 1,
    seedvr2_steps: int = 1,
    seedvr2_color_correction: str = "lab",
    filename_prefix: str = "open_koma/wan22",
    video_crf: float = 18.0,
    preset: str = "auto",
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI v0.37.0 Wan 2.1/2.2 image-to-video API workflow dict.

    `preset` selects the latent space (see `resolve_wan_loaders`). `fps=None` resolves to
    24 for the 5B preset and 16 otherwise.
    """
    loaders = resolve_wan_loaders(manifest, vram_tier_gb=vram_tier_gb, preset=preset)
    is_5b = loaders["expected_latent_channels"] == 48
    w, h = align_wan_canvas(
        width,
        height,
        multiple=WAN_5B_CANVAS_MULTIPLE if is_5b else WAN_CANVAS_MULTIPLE,
    )
    frames = align_wan_frames(length)
    out_fps = float(loaders["default_fps"] if fps is None else fps)
    tiled = _clamp_vae_tiled_params(tile_size, tile_overlap, temporal_size, temporal_overlap)

    gb = _GraphBuilder()
    dit = loaders["dit"]
    dit_inputs: dict[str, Any] = {"unet_name": dit["filename"]}
    if dit["loader"] == "UNETLoader":
        dit_inputs["weight_dtype"] = dit["weight_dtype"]
    dit_id = gb.add(dit["loader"], dit_inputs, title="Load Wan DiT")

    model_id = gb.add(
        "ModelSamplingSD3",
        {"model": [dit_id, 0], "shift": float(shift)},
        title="ModelSamplingSD3 (Wan)",
    )

    te = loaders["text_encoder"]
    te_inputs: dict[str, Any] = {
        "clip_name": te["filename"],
        "type": te["clip_type"],
    }
    if te["loader"] == "CLIPLoader" and te.get("device") in ("default", "cpu"):
        te_inputs["device"] = te["device"]
    clip_id = gb.add(te["loader"], te_inputs, title="Load UMT5-XXL Wan Encoder")

    pos_id = gb.add("CLIPTextEncode", {"text": str(prompt), "clip": [clip_id, 0]}, title="Wan Positive Prompt")
    neg_id = gb.add("CLIPTextEncode", {"text": str(negative_prompt), "clip": [clip_id, 0]}, title="Wan Negative Prompt")

    vae = loaders["video_vae"]
    vae_id = gb.add(vae["loader"], {"vae_name": vae["filename"]}, title="Load Wan Video VAE")

    wan_inputs: dict[str, Any] = {
        "vae": [vae_id, 0],
        "width": w,
        "height": h,
        "length": frames,
        "batch_size": 1,
    }
    if not is_5b:
        wan_inputs = {"positive": [pos_id, 0], "negative": [neg_id, 0], **wan_inputs}
    if start_image:
        img_id = gb.add("LoadImage", {"image": str(start_image)}, title="Wan Start Image")
        wan_inputs["start_image"] = [img_id, 0]

    if is_5b:
        # Wan 2.2 TI2V-5B: 48-channel latent; conditioning comes straight from CLIPTextEncode.
        wan_id = gb.add("Wan22ImageToVideoLatent", wan_inputs, title="Wan22ImageToVideoLatent")
        ks_positive: list[Any] = [pos_id, 0]
        ks_negative: list[Any] = [neg_id, 0]
        ks_latent: list[Any] = [wan_id, 0]
    else:
        wan_id = gb.add("WanImageToVideo", wan_inputs, title="WanImageToVideo")
        ks_positive = [wan_id, 0]
        ks_negative = [wan_id, 1]
        ks_latent = [wan_id, 2]
    ks_id = gb.add(
        "KSampler",
        {
            "model": [model_id, 0],
            "seed": int(seed),
            "steps": max(1, int(steps)),
            "cfg": float(cfg),
            "sampler_name": str(sampler_name),
            "scheduler": str(scheduler),
            "positive": ks_positive,
            "negative": ks_negative,
            "latent_image": ks_latent,
            "denoise": 1.0,
        },
        title="KSampler (Wan)",
    )
    vdec_id = gb.add(
        "VAEDecodeTiled",
        {
            "samples": [ks_id, 0],
            "vae": [vae_id, 0],
            "tile_size": tiled["tile_size"],
            "overlap": tiled["overlap"],
            "temporal_size": tiled["temporal_size"],
            "temporal_overlap": tiled["temporal_overlap"],
        },
        title="VAEDecodeTiled (Wan)",
    )

    out_images_ref = _attach_wan_upscaler(
        gb,
        [vdec_id, 0],
        loaders,
        upscaler=upscaler or "none",
        target_width=target_width,
        target_height=target_height,
        real_cugan_passes=real_cugan_passes,
        seedvr2_frames_per_chunk=seedvr2_frames_per_chunk,
        seedvr2_temporal_overlap=seedvr2_temporal_overlap,
        seedvr2_steps=seedvr2_steps,
        seedvr2_color_correction=seedvr2_color_correction,
        seed=seed,
    )

    create_inputs: dict[str, Any] = {
        "images": out_images_ref,
        "fps": out_fps,
        "bit_depth": "auto",
        "color_space": "sRGB",
        "codec": "none",
    }
    if voice_adr_audio:
        aud_id = gb.add("LoadAudio", {"audio": str(voice_adr_audio)}, title="Voice-First ADR Track")
        create_inputs["audio"] = [aud_id, 0]

    create_id = gb.add("CreateVideo", create_inputs, title="CreateVideo (Wan)")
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
        title="SaveVideo (MP4 H.264)",
    )
    return gb.nodes


__all__ = [
    "DEFAULT_REAL_CUGAN_MODEL",
    "DEFAULT_SEEDVR2_DIT",
    "DEFAULT_SEEDVR2_VAE",
    "DEFAULT_WAN22_5B_VAE",
    "DEFAULT_WAN_FP8_DIT",
    "DEFAULT_WAN_GGUF_DIT",
    "DEFAULT_WAN_TEXT_ENCODER",
    "DEFAULT_WAN_VIDEO_VAE",
    "SUPPORTED_WAN_PRESETS",
    "SUPPORTED_WAN_UPSCALERS",
    "WAN_5B_CANVAS_MULTIPLE",
    "WAN_5B_FPS",
    "WAN_CANVAS_MULTIPLE",
    "WAN_DEFAULT_SHIFT",
    "WAN_FPS",
    "WAN_MAX_PIXELS",
    "WAN_VRAM_FP8_TIER_GB",
    "align_wan_canvas",
    "align_wan_frames",
    "build_wan_i2v_workflow",
    "resolve_wan_loaders",
    "wan_latent_t",
]
