"""Pure-stdlib ComfyUI API graph compiler for LTX-Video (`ltx_video` backend).

Zero top-level torch import. CPU-testable adapter around three LTX-Video facts:

- Frame grid is `8n+1` (9, 17, ..., 97, 105). ComfyUI's `EmptyLTXVLatentVideo`
  allocates `((length - 1) // 8) + 1` latent frames, so an unaligned `101` still
  allocates 13 latent frames (decoding to 97), not the 14 that `105` needs.
  Always request the aligned count and trim the surplus afterwards.
- Canvas dimensions are multiples of 32.
- The model is conditioned at ~25 fps (`LTXVConditioning.frame_rate`) while the
  delivery timeline is usually 24 fps; the two are carried separately.
"""

from __future__ import annotations

import math
from typing import Any

from koma_h3.runtime.h3_graph import _GraphBuilder, _entry_filename, _entry_loader, _extract_entry

LTX_FRAME_STRIDE = 8
LTX_CANVAS_MULTIPLE = 32
LTX_MAX_PIXELS = 1280 * 720
LTX_CONDITIONING_FPS = 25.0
LTX_DELIVERY_FPS = 24.0
LTX_WEIGHT_LICENSE = (
    "Upstream LTX-Video License (varies by checkpoint; Apache-2.0 on 0.9.x, "
    "LTX Community on 0.9.7+/LTX-2)"
)

DEFAULT_LTX_CHECKPOINT = "ltx-video-2b-v0.9.5.safetensors"
DEFAULT_LTX_TEXT_ENCODER = "t5xxl_fp8_e4m3fn_scaled.safetensors"
DEFAULT_LTX_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted, watermark"


def align_ltx_frames(n: int) -> int:
    """Snap frame count UP to LTX-Video's `8n+1` temporal grid (minimum 1)."""
    count = max(1, int(n))
    return 1 + LTX_FRAME_STRIDE * ((count - 1 + LTX_FRAME_STRIDE - 1) // LTX_FRAME_STRIDE)


def ltx_latent_t(n: int) -> int:
    """Latent frames ComfyUI allocates for a requested `length` (no alignment applied).

    Mirrors `((length - 1) // 8) + 1`: `97 -> 13`, `101 -> 13`, `105 -> 14`.
    """
    return ((max(1, int(n)) - 1) // LTX_FRAME_STRIDE) + 1


def align_ltx_canvas(
    width: int,
    height: int,
    *,
    max_pixels: int | None = None,
) -> tuple[int, int]:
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


def validate_ltx_decoded_frames(
    requested_frames: int,
    planned_frames: int,
    decoded_frames: int,
) -> dict[str, Any]:
    """Check a decoded clip against the plan.

    `keep_frames = min(requested_frames, decoded_frames)`. `status` is `"ok"` when the
    decode produced at least `requested_frames`, otherwise `"short_output"` (the caller
    must not pad silently; surface the shortfall).
    """
    req = int(requested_frames)
    planned = int(planned_frames)
    dec = int(decoded_frames)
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
    return {
        "frame_rule": "8n+1",
        "frame_stride": LTX_FRAME_STRIDE,
        "canvas_multiple": LTX_CANVAS_MULTIPLE,
        "conditioning_fps": LTX_CONDITIONING_FPS,
        "delivery_fps": LTX_DELIVERY_FPS,
        "latent_t_rule": "((length - 1) // 8) + 1",
        "trim_surplus_with": "ImageFromBatch",
        "clip_type": "ltxv",
        "weight_license": LTX_WEIGHT_LICENSE,
        "requires_comfyui_ltxv_nodes": [
            "EmptyLTXVLatentVideo",
            "LTXVConditioning",
        ],
    }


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
    **_ignored: Any,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI API text-to-video graph for LTX-Video on the `8n+1` grid.

    Generates `align_ltx_frames(requested_frames)` frames and trims the surplus to
    `requested_frames` with `ImageFromBatch` when they differ.
    """
    req = int(requested_frames)
    if req < 1:
        raise ValueError(f"requested_frames must be >= 1, got {requested_frames!r}")
    planned = align_ltx_frames(req)
    w, h = align_ltx_canvas(width, height, max_pixels=LTX_MAX_PIXELS)
    cond_fps = float(conditioning_fps)
    out_fps = float(delivery_fps)
    if not (math.isfinite(cond_fps) and math.isfinite(out_fps) and cond_fps > 0.0 and out_fps > 0.0):
        raise ValueError("conditioning_fps and delivery_fps must be finite and > 0")

    src = manifest if isinstance(manifest, dict) else {}
    gb = _GraphBuilder()

    dit_entry = _extract_entry(src, "ltx_dit", "ltx_unet", "dit", "diffusion_model", "unet")
    if dit_entry is not None and _entry_filename(dit_entry):
        dit_name = _entry_filename(dit_entry)
        dit_loader = _entry_loader(dit_entry, "UNETLoader")
        dit_inputs: dict[str, Any] = {"unet_name": dit_name}
        if dit_loader == "UNETLoader":
            dit_inputs["weight_dtype"] = str(dit_entry.get("weight_dtype") or "default")
        model_id = gb.add(dit_loader, dit_inputs, title="Load LTX DiT")
        vae_entry = _extract_entry(src, "ltx_vae", "video_vae", "vae")
        vae_name = _entry_filename(vae_entry) if vae_entry is not None else ""
        if not vae_name:
            raise ValueError("LTX UNETLoader path requires a 'ltx_vae' / 'video_vae' manifest entry")
        vae_id = gb.add(
            _entry_loader(vae_entry, "VAELoader"),
            {"vae_name": vae_name},
            title="Load LTX VAE",
        )
        model_ref: list[Any] = [model_id, 0]
        vae_ref: list[Any] = [vae_id, 0]
    else:
        ckpt_entry = _extract_entry(src, "ltx_checkpoint", "checkpoint", "ckpt")
        ckpt_name = (
            _entry_filename(ckpt_entry)
            if ckpt_entry is not None and _entry_filename(ckpt_entry)
            else DEFAULT_LTX_CHECKPOINT
        )
        ckpt_id = gb.add("CheckpointLoaderSimple", {"ckpt_name": ckpt_name}, title="Load LTX Checkpoint")
        model_ref = [ckpt_id, 0]
        vae_ref = [ckpt_id, 2]

    te_entry = _extract_entry(src, "ltx_text_encoder", "text_encoder", "t5xxl", "clip")
    clip_name = (
        _entry_filename(te_entry)
        if te_entry is not None and _entry_filename(te_entry)
        else DEFAULT_LTX_TEXT_ENCODER
    )
    clip_id = gb.add(
        "CLIPLoader",
        {"clip_name": clip_name, "type": "ltxv"},
        title="Load T5-XXL (ltxv)",
    )
    pos_id = gb.add("CLIPTextEncode", {"text": str(prompt), "clip": [clip_id, 0]}, title="LTX Positive Prompt")
    neg_id = gb.add(
        "CLIPTextEncode",
        {"text": str(negative_prompt), "clip": [clip_id, 0]},
        title="LTX Negative Prompt",
    )
    cond_id = gb.add(
        "LTXVConditioning",
        {"positive": [pos_id, 0], "negative": [neg_id, 0], "frame_rate": cond_fps},
        title="LTXVConditioning",
    )
    latent_id = gb.add(
        "EmptyLTXVLatentVideo",
        {"width": w, "height": h, "length": planned, "batch_size": 1},
        title="EmptyLTXVLatentVideo (8n+1)",
    )
    ks_id = gb.add(
        "KSampler",
        {
            "model": model_ref,
            "seed": int(seed),
            "steps": max(1, int(steps)),
            "cfg": float(cfg),
            "sampler_name": str(sampler_name),
            "scheduler": str(scheduler),
            "positive": [cond_id, 0],
            "negative": [cond_id, 1],
            "latent_image": [latent_id, 0],
            "denoise": 1.0,
        },
        title="KSampler (LTX)",
    )
    dec_id = gb.add("VAEDecode", {"samples": [ks_id, 0], "vae": vae_ref}, title="VAEDecode (LTX)")

    images_ref: list[Any] = [dec_id, 0]
    if req < planned:
        trim_id = gb.add(
            "ImageFromBatch",
            {"image": images_ref, "batch_index": 0, "length": req},
            title="Trim 8n+1 surplus",
        )
        images_ref = [trim_id, 0]

    create_id = gb.add(
        "CreateVideo",
        {
            "images": images_ref,
            "fps": out_fps,
            "bit_depth": "auto",
            "color_space": "sRGB",
            "codec": "none",
        },
        title="CreateVideo (LTX)",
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
        title="SaveVideo (MP4 H.264)",
    )
    return gb.nodes


__all__ = [
    "DEFAULT_LTX_CHECKPOINT",
    "DEFAULT_LTX_TEXT_ENCODER",
    "LTX_CANVAS_MULTIPLE",
    "LTX_CONDITIONING_FPS",
    "LTX_DELIVERY_FPS",
    "LTX_FRAME_STRIDE",
    "LTX_WEIGHT_LICENSE",
    "align_ltx_canvas",
    "align_ltx_frames",
    "build_ltx_t2v_workflow",
    "ltx_latent_t",
    "ltx_runtime_metadata",
    "validate_ltx_decoded_frames",
]
