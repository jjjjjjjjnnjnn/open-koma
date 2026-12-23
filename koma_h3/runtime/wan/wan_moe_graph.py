"""Pure-stdlib ComfyUI API graph compiler for Wan 2.1/2.2 MoE & Index-AniSora V3.2.

Zero heavy top-level imports. Supports:
- `ti2v_5b` (48-channel `wan2.2_vae.safetensors`, `Wan22ImageToVideoLatent`, 24 fps)
- `i2v_a14b` (16-channel `wan_2.1_vae.safetensors`, `WanImageToVideo`, optional dual-expert
  asymmetric LoRA `High=4.0 / Low<=0.6` with `cfg_low<=1.5`)
- `anisora_v32` (`Index-AniSora V3.2`, Apache-2.0 anime 16-channel preset)
- `legacy_wan21` (16-channel Wan 2.1 compatibility preset)
"""

from __future__ import annotations

import math
from typing import Any

from koma_h3.runtime.h3_graph import _GraphBuilder, _entry_filename, _entry_loader, _extract_entry
from koma_h3.runtime.wan.wan_upscale_audio import _attach_wan_upscaler, attach_wan_infinite_talk_to_workflow

WAN_FPS = 16
WAN_5B_FPS = 24
WAN_CANVAS_MULTIPLE = 16
WAN_5B_CANVAS_MULTIPLE = 32
WAN_MAX_PIXELS = 1280 * 720
WAN_DEFAULT_SHIFT = 8.0
WAN_VRAM_FP8_TIER_GB = 16.0
WAN_DEFAULT_CFG_HIGH = 3.5
WAN_DEFAULT_CFG_LOW = 1.0
WAN_LOW_NOISE_CFG_MAX = 1.5
WAN_DEFAULT_HIGH_NOISE_LORA_STRENGTH = 4.0
WAN_DEFAULT_LOW_NOISE_LORA_STRENGTH = 0.5
WAN_LOW_NOISE_LORA_MAX = 0.6
ANISORA_V32_DEFAULT_SHIFT = 5.0
ANISORA_V32_DEFAULT_CFG = 3.5

DEFAULT_WAN_GGUF_DIT = "wan2.2_ti2v_5b_Q4_K_M.gguf"
DEFAULT_WAN_FP8_DIT = "wan2.2_i2v_14b_fp8_e4m3fn.safetensors"
DEFAULT_ANISORA_V32_DIT = "index_anisora_v3.2_i2v_14b_fp8.safetensors"
DEFAULT_WAN_TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
DEFAULT_WAN_VIDEO_VAE = "wan_2.1_vae.safetensors"
DEFAULT_WAN22_5B_VAE = "wan2.2_vae.safetensors"
DEFAULT_REAL_CUGAN_MODEL = "2xHFA2kReal-CUGAN.safetensors"
DEFAULT_SEEDVR2_DIT = "seedvr2_3b_int8_convrot.safetensors"
DEFAULT_SEEDVR2_VAE = "seedvr2_ema_vae_fp16.safetensors"

SUPPORTED_WAN_UPSCALERS = ("none", "real_cugan", "seedvr2")
SUPPORTED_WAN_PRESETS = ("auto", "ti2v_5b", "i2v_a14b", "legacy_wan21", "anisora_v32")

_VAE_48CH_MARKERS = ("wan2.2_vae", "wan2_2_vae", "wan22_vae")
_VAE_16CH_MARKERS = ("wan_2.1_vae", "wan2.1_vae", "wan21_vae")


def _vae_channels_from_name(vae_name: str) -> int | None:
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
    """Snap frame count UP to Wan's `4n+1` temporal grid (minimum 1)."""
    count = max(1, int(n))
    rem = (count - 1) % 4
    return count if rem == 0 else count + (4 - rem)


def wan_latent_t(frame_count: int) -> int:
    """Return Wan VAE temporal latent length matching `((length - 1) // 4) + 1`."""
    return ((align_wan_frames(frame_count) - 1) // 4) + 1


def align_wan_canvas(width: int, height: int, *, max_pixels: int = WAN_MAX_PIXELS, multiple: int = WAN_CANVAS_MULTIPLE) -> tuple[int, int]:
    """Round canvas dimensions to multiples of `multiple` and clamp area to `max_pixels`."""
    m = max(1, int(multiple))
    w, h = max(m, int(width)), max(m, int(height))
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


def _clamp_vae_tiled_params(tile_size: int, overlap: int, temporal_size: int, temporal_overlap: int) -> dict[str, int]:
    """Enforce ComfyUI `VAEDecodeTiled` schema constraints."""
    ts = max(64, (int(tile_size) // 32) * 32)
    ov = max(0, (int(overlap) // 32) * 32)
    if ts < ov * 4:
        ov = max(0, ((ts // 4) // 32) * 32)
    t_ov = max(4, (int(temporal_overlap) // 4) * 4)
    t_sz = max(8, (int(temporal_size) // 4) * 4)
    if t_sz < t_ov * 2:
        t_sz = t_ov * 2
    return {"tile_size": ts, "overlap": ov, "temporal_size": t_sz, "temporal_overlap": t_ov}


def build_wan_moe_lora_schedule(
    *,
    total_steps: int = 20,
    split_step: int | None = None,
    high_noise_strength: float = WAN_DEFAULT_HIGH_NOISE_LORA_STRENGTH,
    low_noise_strength: float = WAN_DEFAULT_LOW_NOISE_LORA_STRENGTH,
    cfg_high: float = WAN_DEFAULT_CFG_HIGH,
    cfg_low: float = WAN_DEFAULT_CFG_LOW,
) -> dict[str, Any]:
    """Validate asymmetric dual-expert Wan2.2 MoE LoRA schedule (`High=4.0 / Low<=0.6`, `cfg_low<=1.5`)."""
    steps = max(2, int(total_steps))
    split = max(1, min(steps - 1, steps // 2 if split_step is None else int(split_step)))
    hi_s, lo_s = float(high_noise_strength), float(low_noise_strength)
    ch, cl = float(cfg_high), float(cfg_low)
    if not (math.isfinite(hi_s) and 0.0 <= hi_s <= 8.0):
        raise ValueError(f"high_noise_strength must be finite in [0, 8], got {high_noise_strength!r}.")
    if not (math.isfinite(lo_s) and 0.0 <= lo_s <= WAN_LOW_NOISE_LORA_MAX):
        raise ValueError(f"low_noise_strength must be <= {WAN_LOW_NOISE_LORA_MAX} (got {low_noise_strength!r}) to prevent over-sharpening artifacts.")
    if not (math.isfinite(ch) and ch > 0.0):
        raise ValueError(f"cfg_high must be finite > 0, got {cfg_high!r}.")
    if not (math.isfinite(cl) and 0.0 < cl <= WAN_LOW_NOISE_CFG_MAX):
        raise ValueError(f"cfg_low must be <= {WAN_LOW_NOISE_CFG_MAX} (got {cfg_low!r}) for dual-expert low-noise stability.")
    return {
        "total_steps": steps, "split_step": split,
        "high_noise": {"start_step": 0, "end_step": split, "lora_strength": hi_s, "cfg": ch},
        "low_noise": {"start_step": split, "end_step": steps, "lora_strength": lo_s, "cfg": cl},
    }


def resolve_wan_loaders(manifest: dict[str, Any] | None = None, *, vram_tier_gb: float = 8.0, preset: str = "auto") -> dict[str, Any]:
    """Resolve Wan 2.1/2.2/AniSora V3.2 loader classes and latent-space compatibility."""
    preset_key = _normalize_wan_preset(preset)
    src = manifest if isinstance(manifest, dict) else {}
    use_fp8_tier = float(vram_tier_gb) >= WAN_VRAM_FP8_TIER_GB

    dit_entry = _extract_entry(src, "wan_dit", "dit", "diffusion_model", "unet", "transformer")
    if dit_entry is not None and _entry_filename(dit_entry):
        dit_name = _entry_filename(dit_entry)
        is_gguf = dit_name.lower().endswith(".gguf")
        dit_loader = _entry_loader(dit_entry, "UnetLoaderGGUF" if is_gguf else "UNETLoader")
        if not is_gguf and dit_loader == "UnetLoaderGGUF":
            dit_loader = "UNETLoader"
        dit_dtype = str(dit_entry.get("weight_dtype") or ("default" if is_gguf else ("fp8_e4m3fn" if use_fp8_tier else "default")))
    elif preset_key == "anisora_v32":
        dit_name, dit_loader, dit_dtype = DEFAULT_ANISORA_V32_DIT, "UNETLoader", "fp8_e4m3fn"
    elif use_fp8_tier:
        dit_name, dit_loader, dit_dtype = DEFAULT_WAN_FP8_DIT, "UNETLoader", "fp8_e4m3fn"
    else:
        dit_name, dit_loader, dit_dtype = DEFAULT_WAN_GGUF_DIT, "UnetLoaderGGUF", "default"

    clip_entry = _extract_entry(src, "wan_text_encoder", "umt5_xxl", "text_encoder", "clip")
    if clip_entry is not None and _entry_filename(clip_entry):
        clip_name = _entry_filename(clip_entry)
        clip_loader = _entry_loader(clip_entry, "CLIPLoaderGGUF" if clip_name.lower().endswith(".gguf") else "CLIPLoader")
        clip_device = str(clip_entry.get("device") or "default")
    else:
        clip_name, clip_loader, clip_device = DEFAULT_WAN_TEXT_ENCODER, "CLIPLoader", "default"

    dit_low = dit_name.lower()
    dit_is_5b, dit_is_14b = "5b" in dit_low, "14b" in dit_low
    dit_is_anisora = "anisora" in dit_low

    vae_entry = _extract_entry(src, "wan_video_vae", "wan_vae", "video_vae", "vae")
    vae_explicit = vae_entry is not None and bool(_entry_filename(vae_entry))
    explicit_vae_name = _entry_filename(vae_entry) if vae_explicit else ""
    explicit_vae_ch = _vae_channels_from_name(explicit_vae_name) if vae_explicit else None

    if preset_key == "auto":
        if dit_is_anisora:
            resolved_preset = "anisora_v32"
        elif explicit_vae_ch == 48:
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
            f"{explicit_vae_name!r} ({explicit_vae_ch}-channel)."
        )
    if resolved_preset == "ti2v_5b" and dit_is_14b:
        raise ValueError(f"Wan preset 'ti2v_5b' (48-channel) is incompatible with 14B DiT {dit_name!r} (16-channel).")
    if resolved_preset in ("i2v_a14b", "anisora_v32") and dit_is_5b and not dit_is_14b:
        raise ValueError(f"Wan preset {resolved_preset!r} (16-channel) is incompatible with 5B DiT {dit_name!r} (48-channel).")

    if vae_explicit:
        vae_name = explicit_vae_name
        vae_loader = _entry_loader(vae_entry, "VAELoaderGGUF" if vae_name.lower().endswith(".gguf") else "VAELoader")
    else:
        vae_name = DEFAULT_WAN22_5B_VAE if expected_channels == 48 else DEFAULT_WAN_VIDEO_VAE
        vae_loader = "VAELoader"

    cugan_entry = _extract_entry(src, "real_cugan_2x", "real_cugan")
    cugan_info = {"filename": _entry_filename(cugan_entry), "loader": _entry_loader(cugan_entry, "UpscaleModelLoader")} if (cugan_entry and _entry_filename(cugan_entry)) else {"filename": DEFAULT_REAL_CUGAN_MODEL, "loader": "UpscaleModelLoader"}
    s_dit_entry = _extract_entry(src, "seedvr2_dit")
    if s_dit_entry and _entry_filename(s_dit_entry):
        s_fn = _entry_filename(s_dit_entry)
        s_dit_info = {"filename": s_fn, "loader": _entry_loader(s_dit_entry, "UnetLoaderGGUF" if s_fn.lower().endswith(".gguf") else "UNETLoader"), "weight_dtype": str(s_dit_entry.get("weight_dtype") or "default")}
    else:
        s_dit_info = {"filename": DEFAULT_SEEDVR2_DIT, "loader": "UNETLoader", "weight_dtype": "default"}
    s_vae_entry = _extract_entry(src, "seedvr2_vae")
    s_vae_info = {"filename": _entry_filename(s_vae_entry), "loader": _entry_loader(s_vae_entry, "VAELoader")} if (s_vae_entry and _entry_filename(s_vae_entry)) else {"filename": DEFAULT_SEEDVR2_VAE, "loader": "VAELoader"}

    return {
        "dit": {"filename": dit_name, "loader": dit_loader, "weight_dtype": dit_dtype},
        "text_encoder": {"filename": clip_name, "loader": clip_loader, "clip_type": "wan", "device": clip_device},
        "video_vae": {"filename": vae_name, "loader": vae_loader},
        "real_cugan_2x": cugan_info, "seedvr2_dit": s_dit_info, "seedvr2_vae": s_vae_info,
        "vram_tier_gb": float(vram_tier_gb), "resolved_preset": resolved_preset,
        "weight_license": "Apache-2.0", "expected_latent_channels": expected_channels,
        "vae_spatial_reduction": 16 if expected_channels == 48 else 8,
        "latent_node": "Wan22ImageToVideoLatent" if expected_channels == 48 else "WanImageToVideo",
        "default_fps": WAN_5B_FPS if expected_channels == 48 else WAN_FPS,
        "default_shift": ANISORA_V32_DEFAULT_SHIFT if resolved_preset == "anisora_v32" else WAN_DEFAULT_SHIFT,
        "default_cfg": ANISORA_V32_DEFAULT_CFG if resolved_preset == "anisora_v32" else (WAN_DEFAULT_CFG_HIGH if resolved_preset in ("ti2v_5b", "i2v_a14b") else 4.0),
    }


def build_wan_i2v_workflow(
    prompt: str, *, manifest: dict[str, Any] | None = None,
    negative_prompt: str = "blurry, flickering, static frame, watermark, text overlay, distorted anatomy",
    start_image: str | None = None, voice_adr_audio: str | None = None,
    width: int = 832, height: int = 480, length: int = 81, fps: float | None = None,
    steps: int = 20, cfg: float | None = None, seed: int = 42, shift: float | None = None,
    sampler_name: str = "uni_pc", scheduler: str = "simple", vram_tier_gb: float = 8.0,
    tile_size: int = 512, tile_overlap: int = 64, temporal_size: int = 64, temporal_overlap: int = 8,
    upscaler: str | None = None, target_width: int = 3840, target_height: int = 2160,
    real_cugan_passes: int = 2, seedvr2_chunking_mode: str = "auto",
    seedvr2_frames_per_chunk: int | None = None, seedvr2_temporal_overlap: int = 1,
    seedvr2_steps: int = 1, seedvr2_color_correction: str = "lab",
    filename_prefix: str = "open_koma/wan22", video_crf: float = 18.0, preset: str = "auto",
    dual_expert: bool = False, high_noise_lora_name: str | None = None,
    low_noise_lora_name: str | None = None,
    high_noise_lora_strength: float = WAN_DEFAULT_HIGH_NOISE_LORA_STRENGTH,
    low_noise_lora_strength: float = WAN_DEFAULT_LOW_NOISE_LORA_STRENGTH,
    cfg_high: float | None = None, cfg_low: float = WAN_DEFAULT_CFG_LOW,
    split_step: int | None = None, infinite_talk_audio: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI Wan 2.1/2.2/AniSora V3.2 I2V graph with optional MoE dual-expert LoRAs."""
    loaders = resolve_wan_loaders(manifest, vram_tier_gb=vram_tier_gb, preset=preset)
    is_5b = loaders["expected_latent_channels"] == 48
    w, h = align_wan_canvas(width, height, multiple=WAN_5B_CANVAS_MULTIPLE if is_5b else WAN_CANVAS_MULTIPLE)
    frames = align_wan_frames(length)
    out_fps = float(loaders["default_fps"] if fps is None else fps)
    eff_shift = float(loaders["default_shift"] if shift is None else shift)
    eff_cfg = float(loaders["default_cfg"] if cfg is None else cfg)
    tiled = _clamp_vae_tiled_params(tile_size, tile_overlap, temporal_size, temporal_overlap)
    use_dual = bool(dual_expert or high_noise_lora_name or low_noise_lora_name)

    gb = _GraphBuilder()
    dit = loaders["dit"]
    dit_inputs: dict[str, Any] = {"unet_name": dit["filename"]}
    if dit["loader"] == "UNETLoader":
        dit_inputs["weight_dtype"] = dit["weight_dtype"]
    dit_id = gb.add(dit["loader"], dit_inputs, title="Load Wan DiT")
    model_id = gb.add("ModelSamplingSD3", {"model": [dit_id, 0], "shift": eff_shift}, title="ModelSamplingSD3 (Wan)")

    te = loaders["text_encoder"]
    te_inputs: dict[str, Any] = {"clip_name": te["filename"], "type": te["clip_type"]}
    if te["loader"] == "CLIPLoader" and te.get("device") in ("default", "cpu"):
        te_inputs["device"] = te["device"]
    clip_id = gb.add(te["loader"], te_inputs, title="Load UMT5-XXL Wan Encoder")
    pos_id = gb.add("CLIPTextEncode", {"text": str(prompt), "clip": [clip_id, 0]}, title="Wan Positive Prompt")
    neg_id = gb.add("CLIPTextEncode", {"text": str(negative_prompt), "clip": [clip_id, 0]}, title="Wan Negative Prompt")
    vae = loaders["video_vae"]
    vae_id = gb.add(vae["loader"], {"vae_name": vae["filename"]}, title="Load Wan Video VAE")

    wan_inputs: dict[str, Any] = {"vae": [vae_id, 0], "width": w, "height": h, "length": frames, "batch_size": 1}
    if not is_5b:
        wan_inputs = {"positive": [pos_id, 0], "negative": [neg_id, 0], **wan_inputs}
    if start_image:
        img_id = gb.add("LoadImage", {"image": str(start_image)}, title="Wan Start Image")
        wan_inputs["start_image"] = [img_id, 0]

    if is_5b:
        wan_id = gb.add("Wan22ImageToVideoLatent", wan_inputs, title="Wan22ImageToVideoLatent")
        ks_pos, ks_neg, ks_lat = [pos_id, 0], [neg_id, 0], [wan_id, 0]
    else:
        wan_id = gb.add("WanImageToVideo", wan_inputs, title="WanImageToVideo")
        ks_pos, ks_neg, ks_lat = [wan_id, 0], [wan_id, 1], [wan_id, 2]

    if use_dual:
        sched = build_wan_moe_lora_schedule(
            total_steps=steps, split_step=split_step,
            high_noise_strength=high_noise_lora_strength, low_noise_strength=low_noise_lora_strength,
            cfg_high=eff_cfg if cfg_high is None else cfg_high, cfg_low=cfg_low,
        )
        hi_ref: list[Any] = [model_id, 0]
        lo_ref: list[Any] = [model_id, 0]
        if high_noise_lora_name:
            hi_lid = gb.add("LoraLoaderModelOnly", {"model": hi_ref, "lora_name": str(high_noise_lora_name), "strength_model": sched["high_noise"]["lora_strength"]}, title="Wan High-Noise Expert LoRA")
            hi_ref = [hi_lid, 0]
        if low_noise_lora_name:
            lo_lid = gb.add("LoraLoaderModelOnly", {"model": lo_ref, "lora_name": str(low_noise_lora_name), "strength_model": sched["low_noise"]["lora_strength"]}, title="Wan Low-Noise Expert LoRA")
            lo_ref = [lo_lid, 0]
        hi_ks = gb.add("KSamplerAdvanced", {
            "model": hi_ref, "add_noise": "enable", "noise_seed": int(seed), "steps": sched["total_steps"],
            "cfg": sched["high_noise"]["cfg"], "sampler_name": str(sampler_name), "scheduler": str(scheduler),
            "positive": ks_pos, "negative": ks_neg, "latent_image": ks_lat,
            "start_at_step": 0, "end_at_step": sched["split_step"], "return_with_leftover_noise": "enable",
        }, title="KSamplerAdvanced (High-Noise Expert)")
        sample_id = gb.add("KSamplerAdvanced", {
            "model": lo_ref, "add_noise": "disable", "noise_seed": int(seed), "steps": sched["total_steps"],
            "cfg": sched["low_noise"]["cfg"], "sampler_name": str(sampler_name), "scheduler": str(scheduler),
            "positive": ks_pos, "negative": ks_neg, "latent_image": [hi_ks, 0],
            "start_at_step": sched["split_step"], "end_at_step": sched["total_steps"], "return_with_leftover_noise": "disable",
        }, title="KSamplerAdvanced (Low-Noise Expert)")
    else:
        sample_id = gb.add("KSampler", {
            "model": [model_id, 0], "seed": int(seed), "steps": max(1, int(steps)), "cfg": eff_cfg,
            "sampler_name": str(sampler_name), "scheduler": str(scheduler),
            "positive": ks_pos, "negative": ks_neg, "latent_image": ks_lat, "denoise": 1.0,
        }, title="KSampler (Wan)")

    vdec_id = gb.add("VAEDecodeTiled", {"samples": [sample_id, 0], "vae": [vae_id, 0], **tiled}, title="VAEDecodeTiled (Wan)")
    out_images_ref = _attach_wan_upscaler(
        gb, [vdec_id, 0], loaders, upscaler=upscaler or "none",
        target_width=target_width, target_height=target_height, real_cugan_passes=real_cugan_passes,
        seedvr2_chunking_mode=seedvr2_chunking_mode, seedvr2_frames_per_chunk=seedvr2_frames_per_chunk,
        seedvr2_temporal_overlap=seedvr2_temporal_overlap, seedvr2_steps=seedvr2_steps,
        seedvr2_color_correction=seedvr2_color_correction, seed=seed,
    )
    if infinite_talk_audio:
        attach_wan_infinite_talk_to_workflow(gb, audio_filename=infinite_talk_audio, positive_ref=ks_pos, negative_ref=ks_neg, vae_ref=[vae_id, 0], width=w, height=h, length=frames)
    create_inputs: dict[str, Any] = {"images": out_images_ref, "fps": out_fps, "bit_depth": "auto", "color_space": "sRGB", "codec": "none"}
    if voice_adr_audio:
        aud_id = gb.add("LoadAudio", {"audio": str(voice_adr_audio)}, title="Voice-First ADR Track")
        create_inputs["audio"] = [aud_id, 0]
    create_id = gb.add("CreateVideo", create_inputs, title="CreateVideo (Wan)")
    gb.add("SaveVideo", {
        "video": [create_id, 0], "filename_prefix": str(filename_prefix), "format": "mp4",
        "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": float(video_crf),
    }, title="SaveVideo (MP4 H.264)")
    return gb.nodes


__all__ = [
    "ANISORA_V32_DEFAULT_CFG", "ANISORA_V32_DEFAULT_SHIFT", "DEFAULT_ANISORA_V32_DIT",
    "DEFAULT_REAL_CUGAN_MODEL", "DEFAULT_SEEDVR2_DIT", "DEFAULT_SEEDVR2_VAE",
    "DEFAULT_WAN22_5B_VAE", "DEFAULT_WAN_FP8_DIT", "DEFAULT_WAN_GGUF_DIT",
    "DEFAULT_WAN_TEXT_ENCODER", "DEFAULT_WAN_VIDEO_VAE", "SUPPORTED_WAN_PRESETS",
    "SUPPORTED_WAN_UPSCALERS", "WAN_5B_CANVAS_MULTIPLE", "WAN_5B_FPS", "WAN_CANVAS_MULTIPLE",
    "WAN_DEFAULT_CFG_HIGH", "WAN_DEFAULT_CFG_LOW", "WAN_DEFAULT_HIGH_NOISE_LORA_STRENGTH",
    "WAN_DEFAULT_LOW_NOISE_LORA_STRENGTH", "WAN_DEFAULT_SHIFT", "WAN_FPS",
    "WAN_LOW_NOISE_CFG_MAX", "WAN_LOW_NOISE_LORA_MAX", "WAN_MAX_PIXELS", "WAN_VRAM_FP8_TIER_GB",
    "_clamp_vae_tiled_params", "align_wan_canvas", "align_wan_frames",
    "build_wan_i2v_workflow", "build_wan_moe_lora_schedule", "resolve_wan_loaders", "wan_latent_t",
]
