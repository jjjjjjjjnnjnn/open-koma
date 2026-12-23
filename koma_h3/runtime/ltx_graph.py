"""Pure-stdlib ComfyUI API graph compiler for LTX-Video (`ltx_video` backend).

Zero heavy top-level imports. v2.0 upgrades:
- Uses `VAEDecodeTiled` with clamped tiling parameters to stay bounded on 8 GB VRAM.
- Defaults `distilled_lora_strength=0.6` (Dohwar42 community sweet spot) when a distilled
  LoRA is provided.
- Requires explicit `community_license_opt_in=True` (`LTX-2.x Community License`) for LTX-2.x
  variants or checkpoints.
- Removes `**_ignored` silent swallowing so unknown keyword arguments raise `TypeError`.
"""

from __future__ import annotations

import json
import math
from typing import Any

from koma_h3.runtime.h3_graph import _GraphBuilder, _entry_filename, _entry_loader, _extract_entry

LTX_FRAME_STRIDE = 8
LTX_CANVAS_MULTIPLE = 32
LTX_MAX_PIXELS = 1280 * 720
LTX_CONDITIONING_FPS = 25.0
LTX_DELIVERY_FPS = 24.0
DEFAULT_LTX_DISTILLED_LORA_STRENGTH = 0.6
LTX_COMMUNITY_OPT_IN_TAG = "LTX-2.x Community License"
LTX_WEIGHT_LICENSE = (
    "Upstream LTX-Video License (varies by checkpoint; Apache-2.0 on 0.9.x, "
    "LTX Community on 0.9.7+/LTX-2)"
)
SUPPORTED_LTX_VARIANTS: tuple[str, ...] = ("ltx095_apache", "ltx2_community")

DEFAULT_LTX_CHECKPOINT = "ltx-video-2b-v0.9.5.safetensors"
DEFAULT_LTX_TEXT_ENCODER = "t5xxl_fp8_e4m3fn_scaled.safetensors"
DEFAULT_LTX_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted, watermark"


def align_ltx_frames(n: int) -> int:
    """Snap frame count UP to LTX-Video's `8n+1` temporal grid (minimum 1)."""
    count = max(1, int(n))
    return 1 + LTX_FRAME_STRIDE * ((count - 1 + LTX_FRAME_STRIDE - 1) // LTX_FRAME_STRIDE)


def ltx_latent_t(n: int) -> int:
    """Latent frames ComfyUI allocates for a requested `length`: `((length - 1) // 8) + 1`."""
    return ((max(1, int(n)) - 1) // LTX_FRAME_STRIDE) + 1


def align_ltx_canvas(width: int, height: int, *, max_pixels: int | None = None) -> tuple[int, int]:
    """Round canvas to the 32-pixel grid; optionally shrink until area <= `max_pixels`."""
    m = LTX_CANVAS_MULTIPLE
    w = max(m, int(round(int(width) / m)) * m)
    h = max(m, int(round(int(height) / m)) * m)
    if max_pixels is not None:
        limit = int(max_pixels)
        while w * h > limit and max(w, h) > m:
            if w >= h:
                w -= m
            else:
                h -= m
    return w, h


def _clamp_ltx_vae_tiled(tile_size: int, overlap: int, temporal_size: int, temporal_overlap: int) -> dict[str, int]:
    ts = max(64, (int(tile_size) // 32) * 32)
    ov = max(0, (int(overlap) // 32) * 32)
    if ts < ov * 4:
        ov = max(0, ((ts // 4) // 32) * 32)
    t_ov = max(4, (int(temporal_overlap) // 4) * 4)
    t_sz = max(8, (int(temporal_size) // 4) * 4)
    if t_sz < t_ov * 2:
        t_sz = t_ov * 2
    return {"tile_size": ts, "overlap": ov, "temporal_size": t_sz, "temporal_overlap": t_ov}


def validate_ltx_decoded_frames(requested_frames: int, planned_frames: int, decoded_frames: int) -> dict[str, Any]:
    """Check a decoded clip against the plan without silently padding short output."""
    req, planned, dec = int(requested_frames), int(planned_frames), int(decoded_frames)
    if req < 1:
        raise ValueError(f"requested_frames must be >= 1, got {requested_frames!r}")
    if planned < req:
        raise ValueError(f"planned_frames ({planned}) must be >= requested_frames ({req})")
    if dec < 0:
        raise ValueError(f"decoded_frames must be >= 0, got {decoded_frames!r}")
    return {
        "status": "ok" if dec >= req else "short_output",
        "requested_frames": req,
        "planned_frames": planned,
        "decoded_frames": dec,
        "keep_frames": min(req, dec),
        "planned_mismatch": dec != planned,
        "plan_delta": dec - planned,
    }


def ltx_runtime_metadata() -> dict[str, Any]:
    """Static, JSON-safe runtime facts for the registry spec."""
    payload = {
        "frame_rule": "8n+1",
        "frame_stride": LTX_FRAME_STRIDE,
        "canvas_multiple": LTX_CANVAS_MULTIPLE,
        "conditioning_fps": LTX_CONDITIONING_FPS,
        "delivery_fps": LTX_DELIVERY_FPS,
        "latent_t_rule": "((length - 1) // 8) + 1",
        "trim_surplus_with": "ImageFromBatch",
        "vae_decode_node": "VAEDecodeTiled",
        "distilled_lora_strength_default": DEFAULT_LTX_DISTILLED_LORA_STRENGTH,
        "ltx2_opt_in_tag": LTX_COMMUNITY_OPT_IN_TAG,
        "clip_type": "ltxv",
        "weight_license": LTX_WEIGHT_LICENSE,
        "requires_comfyui_ltxv_nodes": ["EmptyLTXVLatentVideo", "LTXVConditioning"],
    }
    json.dumps(payload, allow_nan=False)
    return payload


def _is_ltx2_model_name(name: str) -> bool:
    low = str(name or "").lower()
    return "ltx-2" in low or "ltx2" in low or "ltx_2" in low


def build_ltx_t2v_workflow(
    prompt: str,
    *,
    manifest: dict[str, Any] | None = None,
    negative_prompt: str = DEFAULT_LTX_NEGATIVE_PROMPT,
    width: int = 768,
    height: int = 512,
    requested_frames: int = 101,
    conditioning_fps: float = LTX_CONDITIONING_FPS,
    delivery_fps: float = LTX_DELIVERY_FPS,
    steps: int = 20,
    cfg: float = 3.0,
    seed: int = 42,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    filename_prefix: str = "open_koma/ltx_video",
    video_crf: float = 18.0,
    distilled_lora_name: str | None = None,
    distilled_lora_strength: float = DEFAULT_LTX_DISTILLED_LORA_STRENGTH,
    tile_size: int = 512,
    tile_overlap: int = 64,
    temporal_size: int = 64,
    temporal_overlap: int = 8,
    ltx_variant: str = "ltx095_apache",
    community_license_opt_in: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI API T2V graph for LTX-Video on `8n+1` with `VAEDecodeTiled`.

    Unknown keyword arguments raise `TypeError` (silent `**_ignored` removed).
    """
    variant = str(ltx_variant or "ltx095_apache").strip().lower()
    if variant not in SUPPORTED_LTX_VARIANTS:
        raise ValueError(f"Unsupported ltx_variant {ltx_variant!r}; expected {SUPPORTED_LTX_VARIANTS}.")
    req = int(requested_frames)
    if req < 1:
        raise ValueError(f"requested_frames must be >= 1, got {requested_frames!r}")
    lora_s = float(distilled_lora_strength)
    if not (math.isfinite(lora_s) and 0.0 <= lora_s <= 2.0):
        raise ValueError(f"distilled_lora_strength must be finite in [0.0, 2.0], got {distilled_lora_strength!r}.")
    planned = align_ltx_frames(req)
    w, h = align_ltx_canvas(width, height, max_pixels=LTX_MAX_PIXELS)
    cond_fps, out_fps = float(conditioning_fps), float(delivery_fps)
    if not (math.isfinite(cond_fps) and math.isfinite(out_fps) and cond_fps > 0.0 and out_fps > 0.0):
        raise ValueError("conditioning_fps and delivery_fps must be finite and > 0")
    tiled = _clamp_ltx_vae_tiled(tile_size, tile_overlap, temporal_size, temporal_overlap)

    src = manifest if isinstance(manifest, dict) else {}
    gb = _GraphBuilder()

    dit_entry = _extract_entry(src, "ltx_dit", "ltx_unet", "dit", "diffusion_model", "unet")
    if dit_entry is not None and _entry_filename(dit_entry):
        primary_model_name = _entry_filename(dit_entry)
        dit_loader = _entry_loader(dit_entry, "UNETLoader")
        dit_inputs: dict[str, Any] = {"unet_name": primary_model_name}
        if dit_loader == "UNETLoader":
            dit_inputs["weight_dtype"] = str(dit_entry.get("weight_dtype") or "default")
        model_id = gb.add(dit_loader, dit_inputs, title="Load LTX DiT")
        vae_entry = _extract_entry(src, "ltx_vae", "video_vae", "vae")
        vae_name = _entry_filename(vae_entry) if vae_entry is not None else ""
        if not vae_name:
            raise ValueError("LTX UNETLoader path requires a 'ltx_vae' / 'video_vae' manifest entry")
        vae_id = gb.add(_entry_loader(vae_entry, "VAELoader"), {"vae_name": vae_name}, title="Load LTX VAE")
        model_ref: list[Any] = [model_id, 0]
        vae_ref: list[Any] = [vae_id, 0]
    else:
        ckpt_entry = _extract_entry(src, "ltx_checkpoint", "checkpoint", "ckpt")
        primary_model_name = _entry_filename(ckpt_entry) if (ckpt_entry is not None and _entry_filename(ckpt_entry)) else DEFAULT_LTX_CHECKPOINT
        ckpt_id = gb.add("CheckpointLoaderSimple", {"ckpt_name": primary_model_name}, title="Load LTX Checkpoint")
        model_ref = [ckpt_id, 0]
        vae_ref = [ckpt_id, 2]

    if (variant == "ltx2_community" or _is_ltx2_model_name(primary_model_name)) and not community_license_opt_in:
        raise ValueError(
            f"Explicit opt-in required: set community_license_opt_in=True to acknowledge "
            f"{LTX_COMMUNITY_OPT_IN_TAG} for {primary_model_name!r}."
        )

    if distilled_lora_name is not None and str(distilled_lora_name).strip():
        lora_id = gb.add(
            "LoraLoaderModelOnly",
            {"model": model_ref, "lora_name": str(distilled_lora_name).strip(), "strength_model": lora_s},
            title="Load LTX Distilled LoRA",
        )
        model_ref = [lora_id, 0]

    te_entry = _extract_entry(src, "ltx_text_encoder", "text_encoder", "t5xxl", "clip")
    clip_name = _entry_filename(te_entry) if (te_entry is not None and _entry_filename(te_entry)) else DEFAULT_LTX_TEXT_ENCODER
    clip_id = gb.add("CLIPLoader", {"clip_name": clip_name, "type": "ltxv"}, title="Load T5-XXL (ltxv)")
    pos_id = gb.add("CLIPTextEncode", {"text": str(prompt), "clip": [clip_id, 0]}, title="LTX Positive Prompt")
    neg_id = gb.add("CLIPTextEncode", {"text": str(negative_prompt), "clip": [clip_id, 0]}, title="LTX Negative Prompt")
    cond_id = gb.add("LTXVConditioning", {"positive": [pos_id, 0], "negative": [neg_id, 0], "frame_rate": cond_fps}, title="LTXVConditioning")
    latent_id = gb.add("EmptyLTXVLatentVideo", {"width": w, "height": h, "length": planned, "batch_size": 1}, title="EmptyLTXVLatentVideo (8n+1)")
    ks_id = gb.add(
        "KSampler",
        {
            "model": model_ref, "seed": int(seed), "steps": max(1, int(steps)), "cfg": float(cfg),
            "sampler_name": str(sampler_name), "scheduler": str(scheduler),
            "positive": [cond_id, 0], "negative": [cond_id, 1], "latent_image": [latent_id, 0], "denoise": 1.0,
        },
        title="KSampler (LTX)",
    )
    dec_id = gb.add("VAEDecodeTiled", {"samples": [ks_id, 0], "vae": vae_ref, **tiled}, title="VAEDecodeTiled (LTX)")
    images_ref: list[Any] = [dec_id, 0]
    if req < planned:
        trim_id = gb.add("ImageFromBatch", {"image": images_ref, "batch_index": 0, "length": req}, title="Trim 8n+1 surplus")
        images_ref = [trim_id, 0]
    create_id = gb.add("CreateVideo", {"images": images_ref, "fps": out_fps, "bit_depth": "auto", "color_space": "sRGB", "codec": "none"}, title="CreateVideo (LTX)")
    gb.add(
        "SaveVideo",
        {
            "video": [create_id, 0], "filename_prefix": str(filename_prefix), "format": "mp4",
            "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": float(video_crf),
        },
        title="SaveVideo (MP4 H.264)",
    )
    return gb.nodes


__all__ = [
    "DEFAULT_LTX_CHECKPOINT",
    "DEFAULT_LTX_DISTILLED_LORA_STRENGTH",
    "DEFAULT_LTX_NEGATIVE_PROMPT",
    "DEFAULT_LTX_TEXT_ENCODER",
    "LTX_CANVAS_MULTIPLE",
    "LTX_COMMUNITY_OPT_IN_TAG",
    "LTX_CONDITIONING_FPS",
    "LTX_DELIVERY_FPS",
    "LTX_FRAME_STRIDE",
    "LTX_WEIGHT_LICENSE",
    "SUPPORTED_LTX_VARIANTS",
    "align_ltx_canvas",
    "align_ltx_frames",
    "build_ltx_t2v_workflow",
    "ltx_latent_t",
    "ltx_runtime_metadata",
    "validate_ltx_decoded_frames",
]
